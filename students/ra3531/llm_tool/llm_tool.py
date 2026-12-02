"""LLM tool: asks Claude to predict the forest cover type of each stream row..

Versions (each is one tool/"arm" the agent can call):
  zs       zero-shot: the plot is described in words, classes numbered 1-7 in the usual order
  rag      retrieval-augmented: + the 10 most similar labelled plots (by shared coarse binary features)
  rag2     retrieval-augmented with better retrieval (nearest by standardised raw measurements)
  rag_v2 / rag2_v2  the same RAG tool after an "interface change": the class list is reordered and renumbered (rows 25,000-49,999 only). This is the real interface-drift experiment.
  rag2_v3  format change: the tool answers with a LETTER A-G, classes listed in another order (rows 25,000+)
  rag2_v4  coarser vocabulary: the tool only distinguishes 4 groups (several classes share one answer, rows 25,000+)"""

import json, os, re, sys
import pandas as pd

MODEL = "claude-haiku-5-5"
CHUNK = 20000                                            # requests per batch
NAMES = {1: "Spruce/Fir", 2: "Lodgepole Pine", 3: "Ponderosa Pine", 4: "Cottonwood/Willow",
         5: "Aspen", 6: "Douglas-fir", 7: "Krummholz"}
V2_ORDER = [5, 4, 6, 7, 2, 3, 1]                         # renamed tool: classes listed in this order
V3_ORDER = [7, 3, 1, 5, 6, 2, 4]                         # letter tool: class shown as A, B, C, ... in this order
V4_GROUPS = {1: 1, 2: 2, 3: 2, 4: 3, 5: 3, 6: 4, 7: 4}   # coarse tool: class -> group number
V4_NAMES = {1: "Spruce/Fir", 2: "Pine (Lodgepole or Ponderosa)", 3: "Broadleaf (Cottonwood/Willow or Aspen)",
            4: "Other conifer (Douglas-fir or Krummholz)"}
WILD = {1: "Rawah", 2: "Neota", 3: "Comanche Peak", 4: "Cache la Poudre"}
SYSTEM = "You are a classifier. Reply with exactly one digit from 1 to 7 and nothing else."

kb = pd.read_csv("knowledge_base.csv")
st = pd.read_csv("stream_rows.csv")

def describe(r):
    return (f"elevation {r.elevation_m} m, aspect {r.aspect_deg} deg, slope {r.slope_deg} deg, "
            f"distance to water {r.hdist_water_m} m horizontal / {r.vdist_water_m} m vertical, "
            f"distance to road {r.hdist_road_m} m, distance to fire points {r.hdist_fire_m} m, "
            f"hillshade 9am/noon/3pm {r.hillshade_9am}/{r.hillshade_noon}/{r.hillshade_3pm}, "
            f"wilderness area {WILD[r.wilderness]}, soil type {r.soil_type}")

def class_list(version):
    """Text of the class list, and code[true class] = the answer the LLM should give for that class."""
    if version.endswith("_v3"):
        code = {c: "ABCDEFG"[i] for i, c in enumerate(V3_ORDER)}
        return "\n".join(f"{code[c]}. {NAMES[c]}" for c in V3_ORDER), code
    if version.endswith("_v4"):
        return "\n".join(f"{g}. {n}" for g, n in V4_NAMES.items()), {c: V4_GROUPS[c] for c in range(1, 8)}
    order = V2_ORDER if version.endswith("_v2") else list(range(1, 8))
    code = {c: i + 1 for i, c in enumerate(order)}       # true class -> number shown to the LLM
    return "\n".join(f"{code[c]}. {NAMES[c]}" for c in order), code

def system_for(version):
    if version.endswith("_v3"):
        return "You are a classifier. Reply with exactly one letter from A to G and nothing else."
    if version.endswith("_v4"):
        return "You are a classifier. Reply with exactly one digit from 1 to 4 and nothing else."
    return SYSTEM

def prompt(r, version):
    classes, code = class_list(version)
    p = ("You classify forest plots in the Roosevelt National Forest, Colorado, by their cover type.\n"
         f"Cover types:\n{classes}\n\n")
    if version.startswith("rag"):
        col = "nb_raw" if version.startswith("rag2") else "nb_bin"
        p += "Similar plots with known cover type:\n"
        for j in range(10):
            e = kb.iloc[int(getattr(r, f"{col}{j}"))]
            p += f"- {describe(e)} -> {code[int(e.cover_type)]}\n"
        p += "\n"
    ask = "letter" if version.endswith("_v3") else "number"
    return p + f"Plot: {describe(r)}\nAnswer with only the {ask} of the cover type."

def rows_for(version):
    return st.iloc[25000:] if version[-3:] in ("_v2", "_v3", "_v4") else st

def request(r, version):
    return {"custom_id": f"{version}-{int(r.row_id)}",
            "params": {"model": MODEL, "max_tokens": 10, "thinking": {"type": "disabled"}, "system": system_for(version),
                       "messages": [{"role": "user", "content": prompt(r, version)}]}}

def answer_text(msg):
    """Text part of a reply (skips any thinking blocks)."""
    return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")

def parse(text, version=""):
    """Answer as a number (letters A-G -> 1-7). Only replies that START with a valid answer are accepted
    (so '2263 m ...' is not misread as class 2); anything else -> 0 (no answer)."""
    if version.endswith("_v3"):
        m = re.match(r"\s*([A-Ga-g])(?![A-Za-z])", text)
        return "ABCDEFG".index(m.group(1).upper()) + 1 if m else 0
    m = re.match(r"\s*([1-7])(?!\d)", text)
    return int(m.group(1)) if m else 0

if __name__ == "__main__":
    cmd, versions = sys.argv[1], sys.argv[2:] or ["zs", "rag", "rag_v2"]
    ids_file = f"batch_ids_{'_'.join(versions)}.json"
    if cmd == "estimate":
        tokens = 0
        for v in versions:
            rows = rows_for(v)
            avg = sum(len(prompt(r, v)) for r in rows.head(200).itertuples()) / 200
            tokens += avg / 4 * len(rows)                    # ~4 characters per token
            print(f"{v}: {len(rows)} rows, ~{avg / 4 * len(rows) / 1e6:.1f}M input tokens")
        print("\nExample prompt:\n" + prompt(next(st.itertuples()), versions[-1]))
        print(f"\nEstimated cost ({MODEL}, Batch API): about ${tokens / 1e6 * 0.10 * 0.5:.2f}")
    elif cmd == "test":
        import anthropic
        client = anthropic.Anthropic()
        for v in versions:
            for r in rows_for(v).head(10).itertuples():
                m = client.messages.create(**request(r, v)["params"])
                print(v, int(r.row_id), repr(answer_text(m)))
    elif cmd == "submit":
        import anthropic
        client = anthropic.Anthropic()
        ids = json.load(open(ids_file)) if os.path.exists(ids_file) else []
        for v in versions:
            reqs = [request(r, v) for r in rows_for(v).itertuples()]
            for a in range(0, len(reqs), CHUNK):
                b = client.messages.batches.create(requests=reqs[a:a + CHUNK])
                ids.append(b.id); print("submitted", v, a, b.id)
                json.dump(ids, open(ids_file, "w"))          # saved after every batch
        print(f"saved {ids_file}")
    elif cmd == "status":
        import anthropic
        client = anthropic.Anthropic()
        for i in json.load(open(ids_file)):
            b = client.messages.batches.retrieve(i)
            print(i, b.processing_status, b.request_counts)
    elif cmd == "collect":
        import anthropic
        client = anthropic.Anthropic()
        out = []
        for i in json.load(open(ids_file)):
            for res in client.messages.batches.results(i):
                v, rid = res.custom_id.rsplit("-", 1)
                text = answer_text(res.result.message) if res.result.type == "succeeded" else ""
                out.append({"version": v, "row_id": int(rid), "raw": text, "answer_number": parse(text, v)})
        name = f"llm_results_{'_'.join(versions)}.csv"
        pd.DataFrame(out).sort_values(["version", "row_id"]).to_csv(name, index=False)
        print(f"wrote {name} with {len(out)} rows")