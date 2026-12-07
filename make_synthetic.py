"""Generates the SYNTHETIC prototype dataset (no real Bunawan records). Seeded for reproducibility."""
import numpy as np, pandas as pd
rng = np.random.default_rng(2026)
BRGY = ["Bunawan Brook","Consuelo","Imelda","Libertad","Mambalili","Nueva Era","Poblacion","San Andres","San Marcos","San Teodoro"]
BW = [1.6,0.8,0.9,0.9,0.8,0.7,1.9,0.8,0.8,0.8]            # relative participation
TYPES = {"Plastic":(2.0,3.0),"Paper/Cardboard":(1.0,4.0),"Metal":(5.0,2.5),"Glass":(1.5,3.5)}  # points per kg, typical kg
SEAS = {1:.9,2:.85,3:.95,4:1.0,5:1.05,6:1.05,7:1.0,8:.95,9:.95,10:1.0,11:1.1,12:1.35}
members = [f"M-{i:03d}" for i in range(1,181)]
home = {m: rng.choice(BRGY, p=np.array(BW)/sum(BW)) for m in members}
bm = {b:[m for m in members if home[m]==b] for b in BRGY}
rows=[]
months = pd.period_range("2024-01","2026-11",freq="M")
for k,per in enumerate(months):
    n = int(rng.normal(30+0.6*k,3)*SEAS[per.month])
    for _ in range(n):
        b = rng.choice(BRGY,p=np.array(BW)/sum(BW)); m = rng.choice(bm[b])
        t = rng.choice(list(TYPES),p=[.35,.3,.2,.15]); rate,typ = TYPES[t]
        w = round(float(np.clip(rng.gamma(4,typ/4),0.5,15)),1)
        d = per.to_timestamp()+pd.Timedelta(days=int(rng.integers(0,per.days_in_month)))
        rows.append([d.date(),int(rng.integers(8,17)),b,f"{b} Collection Point",m,t,w,round(w*rate,1),0])
df=pd.DataFrame(rows,columns=["date","hour","barangay","collection_site","member_id","waste_type","weight_kg","points_awarded","synthetic_fraud_label"])
# inject ~4% fraud-like patterns (labelled, synthetic only)
idx = rng.choice(len(df),int(len(df)*.04),replace=False); extra=[]
for j,i in enumerate(idx):
    kind=j%4; r=df.loc[i]; rate=TYPES[r.waste_type][0]
    if kind==0: df.loc[i,["weight_kg","points_awarded"]]=[round(r.weight_kg*rng.uniform(5,9),1)]*1+[0]; df.loc[i,"points_awarded"]=round(df.loc[i,"weight_kg"]*rate,1)   # implausible weight
    elif kind==1: df.loc[i,"points_awarded"]=round(r.weight_kg*rate*rng.uniform(2.5,4),1)                                    # points inflated
    elif kind==2: df.loc[i,"hour"]=int(rng.choice([1,2,3,22,23]))                                                            # off-hours
    else:                                                                                                                     # split / repeated same-day
        for s in range(3):
            e=r.copy(); e["collection_site"]=f"{rng.choice(BRGY)} Collection Point"; e["weight_kg"]=round(r.weight_kg*.9,1); e["points_awarded"]=round(e["weight_kg"]*rate,1); e["synthetic_fraud_label"]=1; extra.append(e)
    df.loc[i,"synthetic_fraud_label"]=1
df=pd.concat([df,pd.DataFrame(extra)],ignore_index=True).sort_values(["date","hour"]).reset_index(drop=True)
df.insert(0,"transaction_id",[f"SYN-{i+1:05d}" for i in range(len(df))])
df.to_csv("waste_transactions_synthetic.csv",index=False); print(df.shape, df.synthetic_fraud_label.mean().round(3), df.date.min(), df.date.max())
