import json
import math
from pathlib import Path
import re
import struct
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]

from latency import affine_interval, affine_latency_fit
from recordings import apex_height_profile
from timing import G, feasible_drag, fit_drag, flight, inverse, np

import cv2
from scipy.optimize import least_squares
from scipy.signal import find_peaks


def read_coach():
    with ZipFile(ROOT / "data" / "heck_coach.zip") as archive:
        data = archive.read("Coach bestanden/opdracht26.cma")
    signature = re.search(rb"RIFF....AVI ", data, re.DOTALL)
    offset = signature.start()
    size = struct.unpack_from("<I", data, offset+4)[0]+8
    avi = data[offset:offset+size]
    assert len(avi) == size

    def integer(key):
        return struct.unpack_from("<i", data, data.index(key)+len(key))[0]

    def extended(key):
        mantissa, info = struct.unpack_from("<QH", data, data.index(key)+len(key))
        return (-1 if info & 0x8000 else 1)*math.ldexp(mantissa/2**63, (info & 0x7fff)-16383)

    pixel_length = math.hypot(integer(b"Ruler1x")-integer(b"Ruler2x"),
                              integer(b"Ruler1y")-integer(b"Ruler2y"))
    scale = extended(b"RulerLength")/pixel_length
    origin_x, origin_y = integer(b"Originx"), integer(b"Originy")
    cursor = data.index(b"VideoResult") + len(b"VideoResult")
    track = []
    record = struct.Struct("<BiiiBii")
    while cursor+record.size <= offset:
        status, frame, ox, oy, found, x, y = record.unpack_from(data, cursor)
        if not (status == found == 1 and ox == origin_x and oy == origin_y):
            break
        if track and frame != track[-1][0]+1:
            break
        track.append((frame, x, y))
        cursor += record.size
    assert len(track) == 934 and track[0][0] == 66 and track[-1][0] == 999
    return avi, np.asarray(track), scale, origin_y


def video_centroids(avi, track):
    centers, xcoords = [], []
    with TemporaryDirectory() as temp:
        video = Path(temp)/"source.avi"
        video.write_bytes(avi)
        player = cv2.VideoCapture(str(video))
        fps = player.get(cv2.CAP_PROP_FPS)
        assert player.isOpened() and abs(fps-150) < .01
        player.set(cv2.CAP_PROP_POS_FRAMES, int(track[0, 0])-1)
        cv2.setNumThreads(1)
        for _, x, y in track:
            exists, frame = player.read()
            assert exists
            y0, y1 = max(0, y-16), min(frame.shape[0], y+17)
            x0, x1 = max(0, x-14), min(frame.shape[1], x+15)
            crop = frame[y0:y1, x0:x1, 2].astype(float)
            # The cream-coloured ball is brighter in the red channel than the background.
            floor = np.percentile(crop, 64)
            weights = np.maximum(crop-floor-20, 0)
            centers.append(y if weights.sum() == 0 else y0+np.arange(len(crop)) @ weights.sum(axis=1)/weights.sum())
            xcoords.append(x if weights.sum() == 0 else x0+np.arange(crop.shape[1]) @ weights.sum(axis=0)/weights.sum())
        player.release()
    return fps, np.array(xcoords), np.array(centers)


def event_times(t, coach_y, centroid_y, fps, scale, window):
    # Contacts must reach the floor within 13 pixels and have 9 pixels of prominence.
    # Reach and prominence are applied to the released Coach centers.
    peaks, _ = find_peaks(-coach_y, height=-13*scale, prominence=9*scale, distance=13)
    results = {}
    for peak in peaks:
        if peak < window+2 or peak+window+2 >= len(t):
            continue
        origin = t[peak]
        left = np.arange(peak-window-1, peak-1)
        right = np.arange(peak+2, peak+window+2)
        fits = [np.polyfit(t[side]-origin, centroid_y[side]+.5*G*(t[side]-origin)**2, 1)
                for side in (left, right)]
        relative = (fits[1][1]-fits[0][1])/(fits[0][0]-fits[1][0])
        if abs(relative) < 2/fps:
            results[peak] = origin+relative

    flights = []
    for left, right in zip(peaks[:-1], peaks[1:]):
        if left not in results or right not in results or right-left < 30:
            continue
        interior = np.arange(left+window+2, right-window-1)
        peak = int(interior[np.argmax(centroid_y[interior])])
        if peak-window <= left+window+1 or peak+window >= right-window-1:
            continue
        candidates = np.arange(peak-window, peak+window+1)
        poly = np.polyfit(t[candidates]-t[peak], centroid_y[candidates], 2)
        apex = t[peak] - poly[1]/(2*poly[0])
        inner = interior[(interior < peak-window) | (interior > peak+window)]
        if len(inner) >= 10:
            flights.append((left, right, results[left], results[right], apex, inner))
    return flights


def position_estimate(t, y, arcs):
    def residual(parameters):
        k = parameters[0]
        return np.concatenate([y[row[-1]] - peak - apex_height_profile(t[row[-1]]-apex, k)
                               for row, apex, peak in zip(arcs, parameters[1::2], parameters[2::2])])

    initial = np.r_[.12, np.ravel([(r[4], y[r[-1]].max()) for r in arcs])]
    lower = np.r_[0, np.ravel([(r[2], -np.inf) for r in arcs])]
    upper = np.r_[.6, np.ravel([(r[3], np.inf) for r in arcs])]
    solution = least_squares(residual, initial, bounds=(lower, upper), xtol=1e-12, ftol=1e-12)
    return solution.x[0], np.mean(abs(solution.fun))


def flight_positions(t, k, left, right, floor):
    duration = right-left
    up, _, lead = inverse(k, duration)
    _, _, _, h = flight(k, up)
    return floor + h + apex_height_profile(t-(left+duration/2-lead), k)


def run():
    avi, track, scale, origin_y = read_coach()
    fps, optical_x, optical_y = video_centroids(avi, track)
    frame, raw_x, raw_y = track.T
    time = (frame-1)/fps
    coach_y = (origin_y-raw_y)*scale
    centroid_y = (origin_y-optical_y)*scale
    np.savetxt(ROOT/"results"/"heck_positions.csv",
               np.c_[frame, time, raw_x, raw_y, optical_x, optical_y], delimiter=",", comments="",
               header="coach_frame,time,coach_x_px,coach_y_px,intensity_x_px,intensity_y_px")
    out = []
    for width in (4, 5, 6):
        arcs = event_times(time, coach_y, centroid_y, fps, scale, width)
        lengths = np.array([right-left for _, _, left, right, _, _ in arcs])
        contrasts = np.array([(right+left)/2-apex for _, _, left, right, apex, _ in arcs])
        drag, offset = fit_drag(lengths, contrasts)
        known_clock, _ = fit_drag(lengths, contrasts, sync=True)
        affine, affine_slope = affine_latency_fit(lengths, contrasts)
        position_drag, shape_residual = position_estimate(time, coach_y, arcs)
        rows = []
        for i, (first, last, left, right, apex, idx) in enumerate(arcs):
            other = np.arange(len(arcs)) != i
            trained, _ = fit_drag(lengths[other], contrasts[other])
            trained_sync, _ = fit_drag(lengths[other], contrasts[other], sync=True)
            trained_position, _ = position_estimate(time, coach_y, [arc for j, arc in enumerate(arcs) if j != i])
            scores = []
            for param in (0, trained, trained_sync, trained_position):
                # The archived metric origin is the center height at contact.
                predicted = flight_positions(time[idx], param, left, right, floor=0.0)
                scores.append(1000*np.mean(abs(predicted-coach_y[idx])))
            rows.append((int(frame[first]), int(frame[last]), left, apex, right, lengths[i], contrasts[i],
                         len(idx), trained, trained_sync, trained_position, *scores))
        array = np.array(rows)
        np.savetxt(ROOT/"results"/f"heck_flights_w{width}.csv", array, delimiter=",", comments="",
                   header="first_frame,last_frame,left,apex,right,duration,contrast,holdout_n,drag_timing,drag_sync,drag_shape,zero_mae_mm,timing_mae_mm,sync_mae_mm,shape_mae_mm")
        sensitivity = []
        for err in (0.0005, 0.001, 0.002, 0.5/fps):
            constant = feasible_drag(lengths, contrasts, err, err)
            affine_box = affine_interval(lengths, contrasts, 2.08*err)
            sensitivity.append((1000*err, list(constant), list(affine_box)))
        out.append(dict(window=width, flights=len(arcs), secs_min=float(lengths.min()),
                        secs_max=float(lengths.max()), shape_rows=int(array[:, 7].sum()),
                        constant_drag=drag, offset_ms=1000*offset, sync_drag=known_clock,
                        affine_drag=affine, affine_slope=affine_slope, position_drag=float(position_drag),
                        position_mae_mm=float(1000*shape_residual), bounds=sensitivity,
                        average_heldout_mae_mm=array[:, -4:].mean(axis=0).tolist()))
    report = dict(fps=fps, frames=len(track), metres_per_px=scale, audio=(b"auds" in avi[:1000]),
                  extraction_median_difference_px=float(np.median(abs(raw_y-optical_y))),
                  results=out)
    return report


if __name__ == "__main__":
    summary = json.dumps(run(), indent=2)
    (ROOT/"results"/"heck_recording.json").write_text(summary+"\n", encoding="utf-8")
    print(summary)
