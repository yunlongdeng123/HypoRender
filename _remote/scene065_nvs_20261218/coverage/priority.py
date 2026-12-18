"""Create the scene-065 triage list locally. Run python -B priority.py.

This reads only small metadata. The case notes below are the fixed visual
observations from the local review, not labels inferred from box projections.
"""
from collections import Counter
from hashlib import sha256
import json

import numpy as np

from audit import HERE, MODEL, inputs, observations, require


PILOTS = {
    "pedestrian_31": dict(camera="front", four=[49,51,58,64], clip=[48,64],
        objective="Recover the crossing person at the edited exposure. Verify the two legs of the motion around raw058.",
        observed=[51,58], reference="index.html?raw=51",
        finding="The original photo shows a pedestrian. The 35K render and shifted final image lack a distinct person near the projected location."),
    "a27": dict(camera="front_left", four=[182,184,189,192], clip=[179,195],
        objective="Restore the car in native 35K. Keep the pole in front where supported and check the a19 overlap at the end.",
        observed=[184], reference="index.html?raw=184",
        finding="A dark sedan is present in the photo but absent in native 35K. Same-pose ReCam recovers its appearance. Ego translation is already zero.")
}

# These observations refer to the two matching local 1440x320 triptychs in
# three_view/{truth_holdout,step_035000}. No frames or pixel data are exported.
REVIEW = {
    "pedestrian_15": (["004","009","014","019"],
                      "A figure in the bus shelter is partly occluded. Check shelter geometry and residual appearance before adding an asset."),
    "pedestrian_41": (["084","094","154"],
                      "A distant sidewalk silhouette occurs in both the photo and native render. Check for static remnants and disocclusions before adding an asset."),
    "a8": (["039","059","064"], "Parked cars overlap behind foreground structures. Resolve their identities and visible parts first."),
    "a14": (["039","054","059"], "Partly visible vehicles overlap. Prioritize this moving track for attribution before declaring a missing vehicle."),
    "a21": (["039","044"], "Strong foreground occlusion. Resolve any visible roof or side before adding a car."),
    "a23": (["044","054"], "A wall and vegetation occlude the region. Retain the existing asset and check its visibility transition.")
}


def ranges(values):
    runs=[]
    for i in sorted(set(values)):
        if not runs or i>runs[-1][1]+1:
            runs.append([i,i])
        else:
            runs[-1][1]=i
    return runs


def group(gaussians, projected, clear, owner, independent_missing, review_hits, unresolved_static):
    """Preserve assets by default, no automatic synthesis or deletion."""
    if gaussians:
        if not owner and projected:
            return "existing_sparse"
        if independent_missing:
            return "existing_check_occlusion"
        return "retain"
    if review_hits and clear:
        return "recover"
    if not projected:
        return "outside_centre_screen"
    if unresolved_static or not clear:
        return "occlusion_review"
    return "identity_review"


def generate():
    src=inputs(HERE.parents[2])
    ids,rows=observations(src)
    path=HERE/"coverage.json"
    meta=json.loads(path.read_bytes())
    require(meta["checkpoint"]==MODEL and ids==meta["catalog"],"Refresh coverage.json first")
    pulse={row["raw"] for row in src["shift"]["rows"] if row["right"]>0}
    require(pulse==set(range(21,96)), "Unexpected path")
    facts={}
    for name in meta["catalog"]:
        tag=ids[name]
        logged={r["raw"]:r for r in rows["log"] if r["name"]==name}
        moved={r["raw"]:r for r in rows["right10"] if r["name"]==name}
        frames=set(moved)
        target_clear={i for i,r in moved.items() if r["clear"]}
        log_clear={i for i,r in logged.items() if r["clear"]}
        target_projected={i for i,r in moved.items() if r["centres"]}
        log_projected={i for i,r in logged.items() if r["centres"]}
        no_owner={i for i in target_clear if not any(c in moved[i]["owned_px"] for c in moved[i]["clear"])}
        owner={i for i,r in moved.items() if r["owned_px"]}
        target_cams={(i,c) for i in target_clear for c in moved[i]["clear"]}
        log_cams={(i,c) for i in log_clear for c in logged[i]["clear"]}
        new=target_cams-log_cams
        # Static LiDAR can only suggest foreground on the logged path.
        # Keep camera counts separate from distinct object-frame counts.
        rays={(i,c):(total,front) for i,c,total,front,*_ in src["static"]["samples"][name]}
        measured={k for k in log_cams if rays[k][0]>=3}
        obstructed={k for k in measured if 2*rays[k][1]>rays[k][0]}
        usable={i for i,c in measured-obstructed}
        require(len(target_clear)==meta["results"]["right10"]["per_actor"][name]["centre_unblocked"],
                "Geometry audit out of date")
        clear=target_clear|log_clear
        pilot=PILOTS.get(name)
        category=group(tag["gaussians"],log_projected|target_projected,clear,owner,no_owner,
                       pilot and set(pilot["observed"])&clear,not usable)
        item=dict(category=category,type=tag["type"],gaussians=tag["gaussians"],
                  log= dict(unblocked_centres=len(log_clear),measured_camera_frames=len(measured),
                            nearer_majority=len(obstructed),low_foreground_candidate_frames=len(usable)),
                  right10=dict(centre_in_image=len(target_projected),unblocked_centres=len(target_clear),
                      owner_anywhere=len(owner),unblocked_without_owner=ranges(no_owner),
                      labelled_during_shift=len(frames & pulse),unblocked_during_shift=len(target_clear & pulse),
                      new_unblocked_cam_frames=len(new)))
        if name in REVIEW:
            reviewed,note=REVIEW[name]
            item["holdout_pair_raws"]=list(map(int,reviewed))
            item["assessment"]=note
        if category=="existing_sparse":
            item["blocked_by"]={str(i):moved[i]["blocked_by"] for i in sorted(target_projected)}
            item["assessment"]="Only two labelled instants. A foreground box covers the centre. Avoid classifying a detection failure from the owner map alone."
        if category=="existing_check_occlusion":
            item["log_rays_over_target_owner_gaps"]={
                "total":sum(n for (i,c),(n,f) in rays.items() if i in no_owner and c in moved[i]["clear"]),
                "foreground":sum(f for (i,c),(n,f) in rays.items() if i in no_owner and c in moved[i]["clear"])}
        if category in ("recover","identity_review","occlusion_review"):
            item["candidate_raws_log"]=ranges(usable)
            item["new_unblocked_target"]=[[i,c] for i,c in sorted(new)]
        if pilot:
            samples=[]
            c=pilot["camera"]
            for i in pilot["four"]:
                n,f=rays[i,c]
                samples.append(dict(raw=i, right_m=round(src["shift"]["rows"][i]["right"],4),
                                    original_px=logged[i]["centres"][c], target_px=moved[i]["centres"][c],
                                    nearer_static=f,static_count=n,visual_review=i in pilot["observed"]))
            item["plan"]=dict(**pilot,probe_frames=samples,
                              blocked_centres_in_clip=sorted(i for i in range(pilot["clip"][0],pilot["clip"][1]+1)
                                                            if c in moved[i]["blocked_by"]))
        facts[name]=item
    inventory={k:[n for n,a in facts.items() if a["category"]==k] for k in
               ("recover","identity_review","occlusion_review","existing_check_occlusion",
                "existing_sparse","outside_centre_screen","retain")}
    inventory["recover"].sort(key=lambda n:-facts[n]["right10"]["unblocked_during_shift"])
    return dict(scene="waymo-val-065",checkpoint=MODEL,coverage_sha256=sha256(path.read_bytes()).hexdigest(),
                stage="CPU evidence review and proposed probes only",active_shift_raw=[21,95],
                definitions={
                    "range":"All raw intervals include both endpoints.",
                    "screen":"One raw counts once per actor. At least one camera contains the box centre with no other annotated box in front. Body fragments may extend beyond this test.",
                    "owner":"Matches any pixel with this 35K identity in the relevant camera, not a mask or ReCam quality guarantee.",
                    "static":"At least 3 valid logged static LiDAR rays. More than half nearer than the box by 0.35 m means possible occlusion. No shifted-depth truth.",
                    "priority":"Only reviewed original-photo positives with a native rendering gap can enter recover. Probe frames without review are proposals, not observed failures.",
                    "limits":"No visual result is used to change world occupancy. Inspect exposed surfaces before introducing any asset."
                },summary=dict(tracks=len(facts),vehicles=sum(v["type"]=="vehicle" for v in ids.values()),
                    with_bank=sum(v["gaussians"]>0 for v in ids.values()),
                    without_bank=sum(v["gaussians"]==0 for v in ids.values()),
                    counts=dict(Counter(v["category"] for v in facts.values()))),
                groups=inventory,targets=facts)


if __name__=="__main__":
    data=generate()
    (HERE/"priority.json").write_text(json.dumps(data,indent=1,allow_nan=False)+"\n",encoding="utf-8")
    print(data["summary"])
    print(data["groups"])
