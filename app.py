import csv, json, math, os
from pathlib import Path
from datetime import datetime

import joblib
import numpy as np
from flask import Flask, flash, jsonify, redirect, render_template, request, send_from_directory, url_for
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR=Path(__file__).resolve().parent
DATA_DIR=BASE_DIR/'data'; MODEL_DIR=BASE_DIR/'models'; PLOT_DIR=BASE_DIR/'static'/'plots'
TRAINING_CSV=DATA_DIR/'KABOKU_MARKET_PRICE_TRAINING_EDITED.csv'
ACTIVE_CSV=DATA_DIR/'active_training.csv'
FUTURE_CSV=DATA_DIR/'FUTURE_MARKET_INPUTS_2026.csv'
MODEL_PATH=MODEL_DIR/'crop_price_model.joblib'; META_PATH=MODEL_DIR/'model_metadata.json'; BATCH_OUT=DATA_DIR/'latest_forecasts.csv'
for p in [DATA_DIR,MODEL_DIR,PLOT_DIR]: p.mkdir(parents=True,exist_ok=True)

FEATURES=['season_code','year','month','land_size','rainfall','temperature','actual_yield','market_supply_tons','demand_index','transport_cost_rwf_ton','storage_cost_rwf_ton','fuel_price_index','iot_packet_loss_pct','iot_anomaly_score','previous_price_rwf_kg','current_price_rwf_kg']
TARGET='target_next_price_rwf_kg'

app=Flask(__name__); app.secret_key='secure-crop-price-prototype'; app.config['MAX_CONTENT_LENGTH']=50*1024*1024

def read_csv(path):
    with Path(path).open(newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))

def num(row,key,default=0.0):
    try: return float(row.get(key,default))
    except: return float(default)

def security_check(row):
    anomaly=num(row,'iot_anomaly_score'); packet=num(row,'iot_packet_loss_pct')
    risk=min(1.0, anomaly*0.78 + min(packet/20.0,1.0)*0.22)
    status='Suspicious' if (anomaly>=0.65 or packet>=12.0 or risk>=0.65) else 'Normal'
    return status,round(risk*100,1)

def active_path(): return ACTIVE_CSV if ACTIVE_CSV.exists() else TRAINING_CSV

def dataset_summary():
    rows=read_csv(active_path()); normal=suspicious=0
    for r in rows:
        s,_=security_check(r)
        normal += s=='Normal'; suspicious += s!='Normal'
    return {'rows':len(rows),'normal':normal,'suspicious':suspicious,'filename':active_path().name}

def matrix(rows): return np.array([[num(r,f) for f in FEATURES] for r in rows],dtype=float)

def train_model():
    rows=read_csv(active_path())
    usable=[]; rejected=[]
    for r in rows:
        s,_=security_check(r)
        if s=='Normal' and r.get(TARGET,'')!='': usable.append(r)
        else: rejected.append(r)
    if len(usable)<25: raise ValueError('Not enough secure labelled rows to train the model.')
    usable.sort(key=lambda r:(int(float(r['year'])),int(float(r['month']))))
    split=max(20,int(len(usable)*0.80)); split=min(split,len(usable)-10)
    train_rows=usable[:split]; test_rows=usable[split:]
    Xtr=matrix(train_rows); ytr=np.array([num(r,TARGET) for r in train_rows])
    Xte=matrix(test_rows); yte=np.array([num(r,TARGET) for r in test_rows])
    model=RandomForestRegressor(n_estimators=320,max_depth=10,min_samples_leaf=2,random_state=42,n_jobs=-1)
    model.fit(Xtr,ytr); pred=model.predict(Xte)
    resid=np.abs(yte-pred); q90=float(np.quantile(resid,0.90)) if len(resid) else 25.0
    mae=float(mean_absolute_error(yte,pred)); rmse=float(math.sqrt(mean_squared_error(yte,pred))); r2=float(r2_score(yte,pred)) if len(yte)>1 else 0.0
    mape=float(np.mean(np.abs((yte-pred)/np.maximum(np.abs(yte),1e-6)))*100)
    medians={f:float(np.median(Xtr[:,i])) for i,f in enumerate(FEATURES)}
    importances={f:float(v) for f,v in zip(FEATURES,model.feature_importances_)}
    bundle={'model':model,'features':FEATURES,'q90':q90,'medians':medians,'importances':importances}
    joblib.dump(bundle,MODEL_PATH)
    meta={'trained_at':datetime.now().strftime('%Y-%m-%d %H:%M:%S'),'dataset':active_path().name,'usable_rows':len(usable),'rejected_security_rows':len(rejected),'train_rows':len(train_rows),'test_rows':len(test_rows),'mae':round(mae,2),'rmse':round(rmse,2),'mape':round(mape,2),'r2':round(r2,3),'interval_error_q90':round(q90,2),'top_features':sorted(importances.items(),key=lambda x:x[1],reverse=True)[:6]}
    META_PATH.write_text(json.dumps(meta,indent=2),encoding='utf-8')
    return meta

def load_bundle():
    if not MODEL_PATH.exists(): train_model()
    return joblib.load(MODEL_PATH)

def explain(bundle,row,pred):
    base=[num(row,f) for f in FEATURES]
    explanations=[]
    for i,f in enumerate(FEATURES):
        altered=base.copy(); altered[i]=bundle['medians'][f]
        p=float(bundle['model'].predict(np.array([altered],dtype=float))[0])
        effect=pred-p
        explanations.append({'feature':f,'effect':round(effect,2),'direction':'up' if effect>=0 else 'down'})
    explanations.sort(key=lambda x:abs(x['effect']),reverse=True)
    return explanations[:5]

def forecast_row(row):
    status,risk=security_check(row)
    if status!='Normal':
        return {'record_id':row.get('record_id','Input'),'security_status':'Blocked','security_risk':risk,'advisory':'Blocked by IoT security screening'}
    bundle=load_bundle(); X=matrix([row]); pred=float(bundle['model'].predict(X)[0]); q=float(bundle['q90'])
    lower=max(0.0,pred-q); upper=pred+q; current=num(row,'current_price_rwf_kg'); change=((pred-current)/current*100) if current else 0.0
    width=((upper-lower)/max(pred,1))*100
    if width>22: advisory='Uncertain'; advisory_note='Forecast range is wide. Monitor updated market information.'
    elif change>5: advisory='Favourable'; advisory_note='Expected price trend is upward with acceptable forecast range.'
    elif change<-5: advisory='Caution'; advisory_note='Expected price trend is downward. Consider market risk before selling decisions.'
    else: advisory='Stable'; advisory_note='Expected price remains close to the current market level.'
    confidence='High' if width<12 else ('Medium' if width<22 else 'Low')
    return {'record_id':row.get('record_id','Input'),'security_status':'Normal','security_risk':risk,'predicted_price':round(pred,2),'lower':round(lower,2),'upper':round(upper,2),'current_price':round(current,2),'change_pct':round(change,2),'confidence':confidence,'advisory':advisory,'advisory_note':advisory_note,'explanations':explain(bundle,row,pred)}

@app.route('/')
def home():
    summary=dataset_summary(); meta=json.loads(META_PATH.read_text()) if META_PATH.exists() else None
    rows=read_csv(active_path()); prices=[num(r,'current_price_rwf_kg') for r in rows if r.get('current_price_rwf_kg')]
    avg=round(sum(prices)/len(prices),2) if prices else 0
    return render_template('home.html',summary=summary,meta=meta,avg_price=avg)

@app.route('/dataset',methods=['GET','POST'])
def dataset_page():
    if request.method=='POST':
        f=request.files.get('dataset_file')
        if not f or not f.filename.lower().endswith('.csv'): flash('Choose a CSV file.','warning'); return redirect(url_for('dataset_page'))
        try:
            text=f.stream.read().decode('utf-8-sig'); temp=DATA_DIR/'_upload_check.csv'; temp.write_text(text,encoding='utf-8')
            rows=read_csv(temp); missing=[x for x in FEATURES+[TARGET] if x not in (rows[0].keys() if rows else [])]
            if missing: raise ValueError('Missing columns: '+', '.join(missing))
            ACTIVE_CSV.write_text(text,encoding='utf-8'); temp.unlink(missing_ok=True)
            MODEL_PATH.unlink(missing_ok=True); META_PATH.unlink(missing_ok=True)
            flash('Dataset imported. Train the model again.','success')
        except Exception as e: flash(str(e),'danger')
        return redirect(url_for('dataset_page'))
    rows=read_csv(active_path()); preview=rows[:12]
    return render_template('dataset.html',summary=dataset_summary(),preview=preview,columns=list(rows[0].keys()) if rows else [])

@app.route('/dataset/reset',methods=['POST'])
def dataset_reset():
    ACTIVE_CSV.unlink(missing_ok=True); MODEL_PATH.unlink(missing_ok=True); META_PATH.unlink(missing_ok=True)
    flash('Reset to the included edited dataset.','success'); return redirect(url_for('dataset_page'))

@app.route('/train',methods=['GET','POST'])
def train_page():
    meta=None
    if request.method=='POST':
        try: meta=train_model(); flash('Forecast model trained successfully.','success')
        except Exception as e: flash('Training failed: '+str(e),'danger')
    if META_PATH.exists(): meta=json.loads(META_PATH.read_text())
    return render_template('train.html',summary=dataset_summary(),meta=meta)

@app.route('/forecast',methods=['GET','POST'])
def forecast_page():
    result=None; batch=None
    sample=read_csv(FUTURE_CSV)[0]
    if request.method=='POST':
        mode=request.form.get('mode','manual')
        try:
            if mode=='batch':
                f=request.files.get('future_file');
                if not f: raise ValueError('Choose a future-input CSV.')
                text=f.stream.read().decode('utf-8-sig'); temp=DATA_DIR/'_future_upload.csv'; temp.write_text(text,encoding='utf-8'); rows=read_csv(temp); temp.unlink(missing_ok=True)
                results=[forecast_row(r) for r in rows]; batch=results
                out_fields=['record_id','security_status','security_risk','current_price','predicted_price','lower','upper','change_pct','confidence','advisory']
                with BATCH_OUT.open('w',newline='',encoding='utf-8') as out:
                    w=csv.DictWriter(out,fieldnames=out_fields); w.writeheader()
                    for r in results: w.writerow({k:r.get(k,'') for k in out_fields})
            else:
                row={k:request.form.get(k,'') for k in FEATURES}; row['record_id']='MANUAL-'+datetime.now().strftime('%H%M%S'); result=forecast_row(row)
        except Exception as e: flash('Forecast failed: '+str(e),'danger')
    return render_template('forecast.html',features=FEATURES,sample=sample,result=result,batch=batch,batch_ready=BATCH_OUT.exists())

@app.route('/security')
def security_page():
    rows=read_csv(active_path()); reviewed=[]
    for r in rows[-25:]:
        status,risk=security_check(r); reviewed.append({'id':r.get('record_id'),'year':r.get('year'),'month':r.get('month'),'status':status,'risk':risk,'packet':r.get('iot_packet_loss_pct'),'anomaly':r.get('iot_anomaly_score')})
    return render_template('security.html',summary=dataset_summary(),reviewed=reviewed)

@app.route('/download/<filename>')
def download(filename):
    allowed={'KABOKU_MARKET_PRICE_TRAINING_EDITED.csv','FUTURE_MARKET_INPUTS_2026.csv','SUSPICIOUS_IOT_INPUT_DEMO.csv','latest_forecasts.csv'}
    if filename not in allowed or not (DATA_DIR/filename).exists(): return 'Not found',404
    return send_from_directory(DATA_DIR,filename,as_attachment=True)

if __name__=='__main__':
    try: load_bundle()
    except Exception as e: print('Starter training warning:',e)
    print('Open http://127.0.0.1:5000')
    app.run(host='127.0.0.1',port=5000,debug=False)
