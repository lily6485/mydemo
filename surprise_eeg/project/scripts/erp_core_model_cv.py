#!/usr/bin/env python3
"""Leave-one-subject-out ERP CORE P3 prediction and paired subject bootstrap."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

MODELS=["inter_event_interval","recent_window","recursive_learning",
"leaky_beta_predictive","leaky_beta_KL","adaptive_shannon_w20",
"beta_posterior_KL_flat_prior","changepoint_BoCPD_corrected",
"changepoint_released_code"]

def make_nuisance(train, test, include_same_letter=True):
    # Factor levels are design metadata; the RT imputation statistic is learned
    # from the training fold only and then applied unchanged to its held-out subject.
    cat_cols=["target_status","physical_letter","block"]
    xtr=pd.get_dummies(train[cat_cols].astype(str),columns=cat_cols,drop_first=True,dtype=float)
    xte=pd.get_dummies(test[cat_cols].astype(str),columns=cat_cols,drop_first=True,dtype=float)
    # A level absent from training cannot acquire a coefficient from held-out data.
    xte=xte.reindex(columns=xtr.columns,fill_value=0.0)
    ntr=len(train)
    rt_train=pd.to_numeric(train.rt_s,errors="coerce")
    rt_test=pd.to_numeric(test.rt_s,errors="coerce")
    rt_median=float(rt_train.median()) if rt_train.notna().any() else 0.
    xtr["rt_s"]=rt_train.fillna(rt_median).to_numpy()
    xte["rt_s"]=rt_test.fillna(rt_median).to_numpy()
    if include_same_letter:
        xtr["same_letter_as_previous"]=pd.to_numeric(train.same_letter_as_previous,errors="coerce").fillna(0).to_numpy()
        xte["same_letter_as_previous"]=pd.to_numeric(test.same_letter_as_previous,errors="coerce").fillna(0).to_numpy()
    xtr.insert(0,"intercept",1.)
    xte.insert(0,"intercept",1.)
    xtr=xtr.astype(float); xte=xte.astype(float)
    return xtr.to_numpy(),xte.to_numpy(),rt_median

def aligned_heldout_predictions(row_indices,predictions,observed):
    """Pair held-out predictions with row indices and outcomes in their original order."""
    row_indices=np.asarray(row_indices,dtype=int)
    predictions=np.asarray(predictions,dtype=float)
    observed=np.asarray(observed,dtype=float)
    if not (len(row_indices)==len(predictions)==len(observed)):
        raise ValueError("Held-out row indices, predictions, and outcomes must have equal length")
    return zip(row_indices.tolist(),predictions.tolist(),observed.tolist())

def fit_fold(train,test,models):
    Ntr,Nte=train["N"],test["N"]
    ytr,yte=train["y"],test["y"]
    target_tr=train["target"].astype(bool); non_tr=~target_tr
    target_te=test["target"].astype(bool); non_te=~target_te
    results={}; predictions={}
    base=np.linalg.pinv(Ntr)@ytr
    pred0=Nte@base
    results["nuisance_only"]=(pred0,yte)
    for name in models:
        xtr=np.asarray(train[name],dtype=float); xte=np.asarray(test[name],dtype=float)
        bx=np.linalg.pinv(Ntr)@xtr
        xrtr=xtr-Ntr@bx; xrte=xte-Nte@bx
        sdt=float(np.std(xrtr[target_tr],ddof=1)) if target_tr.sum()>1 else 0
        sdn=float(np.std(xrtr[non_tr],ddof=1)) if non_tr.sum()>1 else 0
        if sdt<1e-8 or sdn<1e-8:
            results[name]=None
            continue
        a_tr=xrtr/sdt*target_tr; b_tr=xrtr/sdn*non_tr
        a_te=xrte/sdt*target_te; b_te=xrte/sdn*non_te
        Dtr=np.column_stack([Ntr,a_tr,b_tr]); Dte=np.column_stack([Nte,a_te,b_te])
        coef=np.linalg.pinv(Dtr)@ytr
        pred=Dte@coef
        results[name]=(pred,yte)
        predictions[name]={"prediction":pred,"residualized_x":xrte,
            "slope_target":float(coef[-2]),"slope_nontarget":float(coef[-1])}
    return results,predictions

def metric(y,p,mask=None):
    if mask is not None:
        y=y[mask]; p=p[mask]
    return float(np.mean((y-p)**2)) if len(y) else float("nan")

def holm_adjust(pvalues):
    p=np.asarray(pvalues,dtype=float)
    order=np.argsort(p)
    adjusted=np.empty_like(p)
    running=0.0
    m=len(p)
    for rank,idx in enumerate(order):
        running=max(running,(m-rank)*p[idx])
        adjusted[idx]=min(1.0,running)
    return adjusted

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--results-dir",type=Path,required=True)
    ap.add_argument("--output-dir",type=Path,required=True)
    ap.add_argument("--bootstrap",type=int,default=2000)
    ap.add_argument("--seed",type=int,default=20261225)
    a=ap.parse_args(); a.output_dir.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(a.results_dir/"erp_core_p3_trial_outcomes.tsv",sep="\t")
    for m in MODELS:
        if m not in raw: raise ValueError(f"Missing predictor {m}")
        raw[m]=pd.to_numeric(raw[m],errors="coerce")
    outcome_specs=[
        ("primary_CzPz_300_600","CzPz_mean_300_600_uV","included_primary",
         "Primary cross-dataset Cz/Pz ROI, 300–600 ms."),
        ("source_anchor_Pz_300_600","Pz_300_600_uV","included_Pz",
         "ERP CORE source-anchor sensitivity at Pz, 300–600 ms."),
        ("partial_P3b_PzCPz_250_500","PzCPz_mean_250_500_uV","included_PzCPz",
         "Partial two-channel Pz/CPz subset of the six-electrode P3b ROI, 250–500 ms; not an exact full-ROI replication. CPz may be template-interpolated if listed in the source bad-channel workbook.")
    ]
    score_rows=[]; pred_rows=[]; outcome_meta={}
    for outcome_key,outcome_col,include_col,description in outcome_specs:
        if outcome_col not in raw or include_col not in raw:
            raise ValueError(f"Missing sensitivity outcome or inclusion flag: {outcome_col}/{include_col}")
        d=raw[raw[include_col].astype(bool)].copy()
        d=d.replace([np.inf,-np.inf],np.nan).dropna(subset=[outcome_col]+MODELS)
        d=d.reset_index(drop=True)
        subjects=sorted(d.subject.unique())
        if len(subjects)<10:
            raise ValueError(f"Only {len(subjects)} eligible subjects for {outcome_key}")
        d["target"]=d.target_status.eq("rare_target")
        d["y"]=pd.to_numeric(d[outcome_col],errors="coerce").astype(float)
        for held in subjects:
            trmask=d.subject.ne(held).to_numpy(); temask=~trmask
            Ntr,Nte,rt_median_train=make_nuisance(d.loc[trmask],d.loc[temask])
            train={"N":Ntr,"y":d.y.to_numpy()[trmask],
                "target":d.target.to_numpy()[trmask]}
            test={"N":Nte,"y":d.y.to_numpy()[temask],
                "target":d.target.to_numpy()[temask]}
            for m in MODELS:
                train[m]=d.loc[trmask,m].to_numpy(dtype=float)
                test[m]=d.loc[temask,m].to_numpy(dtype=float)
            results,details=fit_fold(train,test,MODELS)
            if results.get("inter_event_interval") is None:
                raise ValueError(f"Simple-interval baseline is not identifiable in {outcome_key}, held-out fold {held}")
            baseline=results["inter_event_interval"][0]
            null=results["nuisance_only"][0]
            y=test["y"]; targ=test["target"]; non=~targ
            for model,value in results.items():
                if model=="nuisance_only" or value is None: continue
                pred,yy=value
                score_rows.append({"neural_outcome":outcome_key,"subject":held,"model":model,
                    "n_trials":len(yy),"n_target_trials":int(targ.sum()),
                    "n_nontarget_trials":int(non.sum()),
                    "mse_all":metric(yy,pred),"mse_target":metric(yy,pred,targ),
                    "mse_nontarget":metric(yy,pred,non),
                    "delta_vs_interval_all":metric(yy,baseline)-metric(yy,pred),
                    "delta_vs_interval_target":metric(yy,baseline,targ)-metric(yy,pred,targ),
                    "delta_vs_interval_nontarget":metric(yy,baseline,non)-metric(yy,pred,non),
                    "improvement_vs_null_all":metric(yy,null)-metric(yy,pred)})
                if model in details:
                    # fit_fold returns predictions in the original held-out row order.
                    # Keep exported row indices in that same order; target-first sorting
                    # here would silently attach predictions to the wrong trial metadata.
                    test_idx=np.flatnonzero(temask)
                    for idx,predicted,observed in aligned_heldout_predictions(test_idx,pred,yy):
                        pred_rows.append({"neural_outcome":outcome_key,"subject":held,
                            "row_index":int(idx),"model":model,"observed_P3_uV":float(observed),
                            "predicted_P3_uV":float(predicted),
                            "target_status":str(d.iloc[idx].target_status),
                            "physical_letter":str(d.iloc[idx].physical_letter),
                            "block":int(d.iloc[idx].block),"trial":int(d.iloc[idx].trial)})
        outcome_meta[outcome_key]={"column":outcome_col,"inclusion_flag":include_col,
            "description":description,"n_subjects":len(subjects),"n_trials":len(d)}
        print(f"{outcome_key}: n_subjects={len(subjects)} n_trials={len(d)}",flush=True)
    scores=pd.DataFrame(score_rows)
    scores.to_csv(a.output_dir/"erp_core_loso_model_scores.tsv",sep="\t",index=False)
    pd.DataFrame(pred_rows).to_csv(a.output_dir/"erp_core_loso_trial_predictions.tsv",sep="\t",index=False)
    rng=np.random.default_rng(a.seed); boot=[]
    metrics=["delta_vs_interval_all","delta_vs_interval_target",
        "delta_vs_interval_nontarget","improvement_vs_null_all"]
    for neural_outcome in outcome_meta:
        sg=scores[scores.neural_outcome==neural_outcome]
        for metric_name in metrics:
            entries=[]
            for model in sorted(sg.model.unique()):
                vals=sg.loc[sg.model==model,metric_name].dropna().to_numpy(float)
                if not len(vals): continue
                draws=np.mean(rng.choice(vals,size=(a.bootstrap,len(vals)),replace=True),axis=1)
                p_lo=(1+int(np.sum(draws<=0)))/(a.bootstrap+1)
                p_hi=(1+int(np.sum(draws>=0)))/(a.bootstrap+1)
                entries.append({"neural_outcome":neural_outcome,"model":model,
                    "outcome":metric_name,"n_subjects":len(vals),"mean":float(np.mean(vals)),
                    "ci95_low":float(np.quantile(draws,.025)),"ci95_high":float(np.quantile(draws,.975)),
                    "p_bootstrap_two_sided":float(min(1.0,2*min(p_lo,p_hi))),
                    "bootstrap_reps":a.bootstrap,"seed":a.seed})
            adjusted=holm_adjust([x["p_bootstrap_two_sided"] for x in entries])
            for item,padj in zip(entries,adjusted):
                item["p_holm_within_outcome_family"]=float(padj)
                item["holm_family_n"]=len(entries)
                boot.append(item)
    pd.DataFrame(boot).to_csv(a.output_dir/"erp_core_loso_paired_bootstrap.tsv",sep="\t",index=False)
    report={"dataset_role":"ERP CORE development only","cv":"leave-one-subject-out",
        "n_subjects":outcome_meta["primary_CzPz_300_600"]["n_subjects"],
        "n_trials":outcome_meta["primary_CzPz_300_600"]["n_trials"],
        "neural_outcomes":outcome_meta,"primary_outcome":"primary_CzPz_300_600",
        "models":MODELS,
        "nuisance":["target_status","physical_letter","block","RT (training-fold median imputation)","same_letter_as_previous"],
        "leakage_control":"RT imputation and categorical dummy levels are fitted within each training fold; held-out EEG outcomes and RT values do not set preprocessing statistics.",
        "within_condition_slopes":["rare_target","frequent_nontarget"],
        "bootstrap_reps":a.bootstrap,"seed":a.seed,
        "multiplicity":"Two-sided subject-bootstrap sign probabilities are Holm-adjusted across the nine candidate models separately within each neural-outcome × metric family; percentile 95% intervals are marginal.",
        "note":"PURSUE not read. No winning model is selected; the Pz/CPz 250–500 ms outcome is a partial P3b ROI sensitivity, not an exact reproduction of the six-electrode ROI."}
    (a.output_dir/"erp_core_loso_model_cv_report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)

if __name__=="__main__": main()
