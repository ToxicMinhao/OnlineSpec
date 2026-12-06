
import json,math,time
from pathlib import Path
base=Path("/data/sources/minhao/Graduate-data")
def read(p):return json.loads(Path(p).read_text())
measurements=["verification_calls","native_generation_seconds","accepted_draft_tokens","output_tokens","committed_progress","request_seconds"]
receipts=[];all_prompts=None;seen_raw=set();repeated={};summary_refs={}
for method in ["ciod","adaflash"]:
 root=base/(method+"_full_curve_20261205")
 summary=read(root/"analysis/curve_summary.json");summary_refs[method]=summary
 assert summary["raw_verified"] and summary["status"]=="completed_curve"
 assert [p["event"] for p in summary["points"]]==list(range(59))
 assert all(p["valid_executions"]==256 and p["optimizer_updates"]==128*p["event"] and p["cumulative_training_responses"]==128*p["event"] for p in summary["points"])
 manifest=read(root/"remeasurement/manifest.json")
 work=[("curve_E58",summary["points"][-1]["evaluation_path"])]
 if manifest["status"]=="completed":
  assert [(a["pair"],a["arm"]) for a in manifest["activations"]]==[(1,"A"),(1,"B"),(2,"B"),(2,"A"),(3,"A"),(3,"B"),(4,"B"),(4,"A")]
  work += [("repeat_"+str(a["pair"])+"_"+a["arm"],a["evaluation_path"]) for a in manifest["activations"]]
 else:
  assert manifest["status"]=="skipped_no_plateau" and not manifest["activations"] and manifest["planned_timed_generations"]==0
 for role,path in work:
  result=read(path); assert result["status"]=="completed" and result["metrics_valid"] and result["valid_executions"]==256
  records=read(result["records_path"]);assert len(records)==256
  totals={k:0 for k in measurements};prompts={};terminations={}
  for ordinal,record in enumerate(records):
   rawpath=record["raw_path"];assert rawpath not in seen_raw;seen_raw.add(rawpath)
   raw=read(rawpath);identity=record["record_id"]
   assert record["valid"] and not record["validation_errors"] and raw["checkpoint"]==result["checkpoint"]
   assert record["request_ordinal"]==ordinal and record["repeat"]==1 and identity not in prompts
   assert all(raw[k]==record[k] for k in ["record_id","finish_reason",*measurements])
   assert raw["verification_calls"]==len(raw["trace"])
   assert raw["accepted_draft_tokens"]==sum(t["accepted_draft_tokens"] for t in raw["trace"])
   assert raw["committed_progress"]==sum(t["committed_progress"] for t in raw["trace"])
   assert raw["output_tokens"]==len(raw["response_ids"])
   assert 0<raw["native_generation_seconds"]<=raw["request_seconds"]
   for k in measurements:totals[k]+=raw[k]
   prompts[identity]=raw["prompt_ids"]
   finish=json.dumps(raw["finish_reason"],sort_keys=True);terminations[finish]=terminations.get(finish,0)+1
   if role.startswith("repeat_"):
    repeated.setdefault((method,role[-1],identity),[]).append((tuple(raw["response_ids"]),finish,raw["verification_calls"]))
  if all_prompts is None:all_prompts=prompts
  assert prompts==all_prompts
  if role=="curve_E58":
   expected=summary["points"][-1]
   assert all(math.isclose(totals[k],expected[k],rel_tol=1e-12,abs_tol=1e-9) for k in measurements)
  receipts.append({"method":method,"role":role,"result_path":path,"valid":256,"invalid":0,"totals":totals,"terminations":terminations})
for arm in ["A","B"]:
 rows=[r for r in receipts if r["method"]=="ciod" and r["role"].endswith("_"+arm)]
 assert len(rows)==4
 for k in measurements:
  value=sum(r["totals"][k] for r in rows)/4
  assert math.isclose(value,summary_refs["ciod"]["remeasurement"]["arm_totals"][arm][k],rel_tol=1e-12,abs_tol=1e-9)
print(json.dumps({"status":"passed","epoch":time.time(),"scope":"Independent CPU recount of both E58 curves and all CIOD terminal repetitions; 59-point accounting per method. No new generation or training.","unique_raw_executions":len(seen_raw),"matched_prompt_count":len(all_prompts),"repeat_tokens_or_termination_vary":sum(len(set((r[0],r[1]) for r in rs))>1 for rs in repeated.values()),"repeat_call_counts_vary":sum(len(set(r[2] for r in rs))>1 for rs in repeated.values()),"receipts":receipts}))
