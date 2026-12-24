import csv
import json
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]

from timing import G, feasible_drag, fit_drag, flight, inverse, np
from scipy.optimize import least_squares


DATA, RESULTS = ROOT / "data", ROOT / "results"


def tracker_positions():
    with ZipFile(DATA / "wee_ball.trz") as archive:
        name = next(n for n in archive.namelist() if n.endswith(".trk"))
        root = ElementTree.fromstring(archive.read(name))
    objects = list(root.iter("object"))
    camera = next(x for x in objects if x.attrib["class"].endswith("ImageCoordSystem$FrameData"))
    mass = next(x for x in objects if x.attrib["class"].endswith(".PointMass"))
    control = next(x for x in objects if x.attrib["class"].endswith("StepperClipControl"))

    def number(obj, key):
        return float(obj.find(f"property[@name='{key}']").text)

    dt = number(control, "delta_t") / 1000
    pixels_per_m = number(camera, "yscale")
    indices, x, y = [], [], []
    for node in mass.find("property[@name='framedata']"):
        item = node.find("object")
        indices.append(int(node.attrib["name"].strip("[]")))
        x.append(number(item, "x"))
        y.append(number(item, "y"))
    t = dt*np.array(indices)
    y = -np.array(y) / pixels_per_m
    x = np.asarray(x) / pixels_per_m
    return t, x, y, dt


def apex_height_profile(offset, k):
    """Height relative to the apex, with offset measured from apex time."""
    if k < 1e-8:
        return -0.5 * G * offset**2
    qt = np.sqrt(k*G) * offset
    return np.where(offset <= 0, np.log(np.cos(qt)), -np.log(np.cosh(qt))) / k


def tracker():
    t, x, y, dt = tracker_positions()
    y = y-y[17]
    # Four well-separated contacts; the terminal endpoint is excluded because
    # no subsequent rising frame confirms a contact there.
    impacts = np.array([17, 37, 51, 61])
    apex = np.array([lo + np.argmax(y[lo:hi+1]) for lo, hi in zip(impacts[:-1], impacts[1:])])
    contrast = (t[impacts[1:]] + t[impacts[:-1]])/2 - t[apex]
    lengths = np.diff(t[impacts])
    injected_offset = 0.017
    bracket = feasible_drag(lengths, contrast+injected_offset, dt/2, dt/2)
    discrete_k, clock = fit_drag(lengths, contrast+injected_offset)

    refined_impacts = []
    for event in impacts:
        # Intersect two local ballistic extrapolants in a common frame.
        cent = t[event]
        left, right = [event + offset for offset in (np.arange(-4, 0), np.arange(1, 5))]
        fits = [np.polyfit(t[side]-cent, y[side]+0.5*G*(t[side]-cent)**2, 1)
                for side in (left, right)]
        local = (fits[1][1]-fits[0][1]) / (fits[0][0]-fits[1][0])
        if abs(local) > dt:
            raise ValueError("Ballistic contact extrapolation left the one-frame neighborhood")
        refined_impacts.append(cent+local)
    refined_apices = []
    for event in apex:
        neighborhood = np.arange(event-3, event+4)
        a, b, _ = np.polyfit(t[neighborhood]-t[event], y[neighborhood], 2)
        refined_apices.append(t[event]-b/(2*a))
    refined_impacts, refined_apices = np.array(refined_impacts), np.array(refined_apices)
    refined_lengths = np.diff(refined_impacts)
    refined_contrast = (refined_impacts[1:]+refined_impacts[:-1])/2-refined_apices
    subframe_k, subframe_clock = fit_drag(refined_lengths, refined_contrast + injected_offset)
    tvec, yvec = [], []
    for a, b in zip(impacts[:-1], impacts[1:]):
        tvec.append(t[a+1:b])
        yvec.append(y[a+1:b])

    def residual(parameters):
        k = parameters[0]
        # The fitted apex positions and times are free, with the Tracker's
        # stored metric calibration and a single drag coefficient for all arcs.
        return np.concatenate([yobs-h-apex_height_profile(tobs-ta, k)
                               for tobs, yobs, ta, h in zip(tvec, yvec, parameters[1:4], parameters[4:])])

    initial = np.r_[.05, t[apex], y[apex]]
    ls = least_squares(residual, initial,
                       bounds=(np.r_[0, t[apex]-.10, [-np.inf]*3],
                               np.r_[.6, t[apex]+.10, [np.inf]*3]))
    n = len(ls.fun)
    model_mae = np.mean(np.abs(ls.fun))
    null = least_squares(lambda p: residual(np.r_[0, p]), initial[1:])
    event_rows = np.c_[t[impacts[:-1]], t[apex], t[impacts[1:]], lengths, contrast,
                       refined_impacts[:-1], refined_apices, refined_impacts[1:], refined_contrast,
                       ls.x[1:4]]
    np.savetxt(RESULTS / "tracker_events.csv", event_rows, delimiter=",", comments="",
               header="impact_left,apex_frame,impact_right,frame_duration,frame_contrast,refined_left,refined_apex,refined_right,refined_contrast,shape_apex")
    np.savetxt(RESULTS / "tracker_coordinates.csv", np.c_[t, x, y], delimiter=",", comments="",
               header="time,x_m,y_m_from_first_contact_frame")
    return dict(frame_dt=dt, n_flights=len(lengths), durations=lengths.tolist(),
                contrast_ms=(1000*contrast).tolist(), model_frame_interval=list(bracket),
                discrete_k=discrete_k, discrete_offset=clock, subframe_k=subframe_k,
                subframe_offset=subframe_clock, shape_k=ls.x[0], shape_n=n,
                shape_mae_mm=1000*model_mae, shape_null_mae_mm=1000*np.mean(np.abs(null.fun)),
                refined_contrast_ms=(1000*refined_contrast).tolist(),
                injected_offset_ms=1000*injected_offset)


def acoustic():
    with (DATA / "eeps_30_bounces.csv").open(newline="", encoding="utf-8-sig") as handle:
        stamps = np.array([float(row["time"]) for row in csv.DictReader(handle)]) / 1000
    lengths = np.diff(stamps)
    # Avoid the late portion, where sampling makes equal time intervals common.
    selected = (lengths[1:] >= 0.07) & (lengths[:-1] >= 0.07)
    first, second = lengths[:-1][selected], lengths[1:][selected]
    rows = []
    for k in (0, 0.03, 0.10, 0.22):
        up, _, _ = inverse(k, second)
        _, down, _ = inverse(k, first)
        recovered_t = flight(k, up)[0]
        counterfactual_t = flight(k/4, up)[0]
        rows.extend(np.c_[np.full(len(first), k), first, second, down, up/down, recovered_t,
                          counterfactual_t])
    np.savetxt(RESULTS/"acoustic_candidates.csv", rows, delimiter=",", comments="",
               header="candidate_drag,prior_duration,observed_next_duration,incoming_speed,restitution,replay_duration,flight_under_quarter_drag_at_fixed_launch")
    values = np.asarray(rows)
    return dict(n_impacts=len(stamps), retained_pairs=len(first), duration_range=[min(lengths), max(lengths)],
                max_replay_error_ms=1000*np.max(np.abs(values[:, 2]-values[:, 5])),
                max_candidate_cor_gap=np.max(values[-len(first):, 4]-values[:len(first), 4]),
                max_candidate_shift_ms=1000*np.max(values[:, 6]-values[:, 5]),
                n_passive_candidates=len(values)//len(first),
                all_interior_ratios=bool(np.all((values[:, 4] > 0) & (values[:, 4] < 1))))


if __name__ == "__main__":
    out = {"tracker": tracker(), "acoustic": acoustic()}
    encoded = json.dumps(out, indent=2)
    (RESULTS / "recordings.json").write_text(encoded+"\n", encoding="utf-8")
    print(encoded)
