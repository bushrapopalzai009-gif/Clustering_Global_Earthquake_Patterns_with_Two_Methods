"""Create personalized project packages from the supplied allocation sheet."""
from pathlib import Path
import json, re, shutil
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak

ROOT = Path(__file__).parent / "DataMining_Projects"
PROJECTS = [
 dict(sno=6, reg="24PWDSC0146", name="Muhammad Arshad", title="Bank Marketing: Full Classification Model Comparison", objective="Compare Decision Tree, Random Forest, K-NN and SVM models for the recorded subscription response, with preprocessing, cross-validation and class-wise evaluation.", dataset="Bank Marketing (UCI)", url="https://archive.ics.uci.edu/dataset/222/bank+marketing", kind="classification", uid=222, models=["Decision Tree","Random Forest","K-NN","SVM"], target="y"),
 dict(sno=7, reg="24PWDSC0147", name="Hadia Khalid", title="Predicting Parkinson's Status from Voice Measurements", objective="Classify recorded Parkinson's status from anonymized voice measures, compare two models and state that this is not a diagnostic tool.", dataset="Parkinsons (UCI)", url="https://archive.ics.uci.edu/dataset/174/parkinsons", kind="classification", uid=174, models=["SVM","Decision Tree"], target="status"),
 dict(sno=13, reg="24PWDSC0154", name="Muskan Arshad", title="Forest Cover Prediction with Model Tuning and Cross-Validation", objective="Compare tuned Random Forest and SVM cover-type classifiers using a manageable, stratified sample, cross-validation and multi-class test metrics.", dataset="Covertype (UCI)", url="https://archive.ics.uci.edu/dataset/31/covertype", kind="classification", uid=31, models=["Random Forest","SVM"], target="Cover_Type"),
 dict(sno=21, reg="24PWDSC0162", name="Zakir Ullah", title="Clustering Seeds with K-Means and Hierarchical Methods", objective="Compare normalized K-Means and agglomerative clustering on seed measurements using silhouette scores and cluster profiles.", dataset="Seeds (UCI)", url="https://archive.ics.uci.edu/dataset/236/seeds", kind="clustering", uid=236, models=["K-Means","Agglomerative"], target=""),
 dict(sno=27, reg="24PWDSC0168", name="Muhammad Kashif", title="Mining Association Rules from Food Delivery Orders", objective="Transform food delivery records into order baskets and rank frequent itemsets and association rules by support, confidence and lift.", dataset="Food Delivery Dataset (Kaggle)", url="https://www.kaggle.com/datasets/gauravmalik26/food-delivery-dataset", kind="association", uid=0, models=["Apriori"], target=""),
 dict(sno=30, reg="24PWDSC0171", name="Muhammad Haris", title="Predicting Concrete Strength with K-NN Regression", objective="Estimate concrete compressive strength from mixture quantities and age; compare K values with MAE and RMSE.", dataset="Concrete Compressive Strength (UCI)", url="https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength", kind="regression", uid=165, models=["K-NN regression"], target="Concrete compressive strength"),
 dict(sno=33, reg="24PWDSC0174", name="Nosherwan Ali Raza", title="Classifying Raisin Types with a Support Vector Machine", objective="Classify raisin varieties from image-derived measurements using a scaled SVM and evaluate its confusion matrix and class errors.", dataset="Raisin (UCI)", url="https://archive.ics.uci.edu/dataset/850/raisin", kind="classification", uid=850, models=["SVM"], target="Class"),
 dict(sno=34, reg="24PWDSC0175", name="Rahmani Mulk", title="Multi-Method Classification of Raisin Varieties", objective="Compare Decision Tree, Random Forest, K-NN and SVM for raisin variety classification with cross-validation and class-wise results.", dataset="Raisin (UCI)", url="https://archive.ics.uci.edu/dataset/850/raisin", kind="classification", uid=850, models=["Decision Tree","Random Forest","K-NN","SVM"], target="Class"),
 dict(sno=38, reg="24PWDSC0179", name="Syed Sohaib Hassan", title="Classifying Forest Cover Types with a Decision Tree", objective="Train an interpretable Decision Tree on a manageable Covertype sample and explain class-wise performance.", dataset="Covertype (UCI)", url="https://archive.ics.uci.edu/dataset/31/covertype", kind="classification", uid=31, models=["Decision Tree"], target="Cover_Type"),
 dict(sno=40, reg="24PWDSC0181", name="Ihtiram Shahid", title="Building an Interpretable Energy Consumption Segmentation System", objective="Compare K-Means, K-Medians and hierarchical clustering on household appliance energy measurements and describe usage profiles.", dataset="Appliances Energy Prediction (UCI)", url="https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction", kind="clustering", uid=374, models=["K-Means","K-Medians","Agglomerative"], target=""),
 dict(sno=42, reg="24PWDSC0183", name="Shayan Khan", title="Detecting Credit Approval Patterns with Classification", objective="Clean mixed-type credit application data and compare Decision Tree and SVM for the recorded approval outcome.", dataset="Credit Approval (UCI)", url="https://archive.ics.uci.edu/dataset/27/credit+approval", kind="classification", uid=27, models=["Decision Tree","SVM"], target="A16"),
 dict(sno=43, reg="24PWDSC0184", name="Muhammad Mussa", title="Identifying Patterns in Electricity Usage", objective="Clean and sample household power records, explore usage over time, and use K-Means to describe recurring usage groups.", dataset="Individual Household Electric Power Consumption (UCI)", url="https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption", kind="clustering", uid=235, models=["K-Means"], target=""),
 dict(sno=45, reg="24PWDSC0186", name="Muhammad Anas", title="Predicting Airfoil Noise Using K-NN Regression", objective="Estimate scaled sound pressure from airfoil and operating attributes; compare K choices, MAE and RMSE.", dataset="Airfoil Self-Noise (UCI)", url="https://archive.ics.uci.edu/dataset/291/airfoil+self+noise", kind="regression", uid=291, models=["K-NN regression"], target="Scaled sound pressure level"),
 dict(sno=46, reg="24PWDSC0187", name="Muahammad Ali Zeb", title="Clustering Geographic Earthquake Events", objective="Explore USGS earthquake location and magnitude records with clustering; describe data patterns without forecasting.", dataset="Significant Earthquakes (USGS)", url="https://earthquake.usgs.gov/earthquakes/search/", kind="earthquake", uid=0, models=["K-Means","Agglomerative"], target=""),
 dict(sno=47, reg="24PWDSC0188", name="Gul Khuban", title="Classifying Dry Bean Varieties with Random Forest and SVM", objective="Compare Random Forest and SVM on measured bean shape features; use cross-validation, confusion matrices and class-wise metrics.", dataset="Dry Bean (UCI)", url="https://archive.ics.uci.edu/dataset/602/dry+bean+dataset", kind="classification", uid=602, models=["Random Forest","SVM"], target="Class"),
 dict(sno=0, reg="24PWDSC0161", name="Bushra Popalzai", title="Clustering Global Earthquake Patterns with Two Methods", objective="Analyze a documented sample of global USGS earthquake events and compare K-Means with hierarchical clustering. Interpret spatial and magnitude-related patterns without making predictions.", dataset="USGS Earthquake Catalog", url="https://earthquake.usgs.gov/earthquakes/search/", kind="earthquake", uid=0, models=["K-Means","Agglomerative"], target=""),
]

RUNNER = r'''"""Project implementation; run: python project.py (internet required for UCI/API data)."""
from pathlib import Path
import json, urllib.parse, urllib.request, warnings, re
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, classification_report,
 confusion_matrix, ConfusionMatrixDisplay, mean_absolute_error, mean_squared_error, r2_score, silhouette_score)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC
from sklearn.cluster import KMeans, AgglomerativeClustering
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
from reportlab.lib.units import inch
from config import PROJECT

OUT=Path('project_outputs'); OUT.mkdir(exist_ok=True)
RNG=42
def fetch_data():
    kind=PROJECT['kind']
    if kind=='earthquake':
        params={'format':'geojson','starttime':'2024-01-01','endtime':'2025-01-01','minmagnitude':5,'eventtype':'earthquake','orderby':'time'}
        url='https://earthquake.usgs.gov/fdsnws/event/1/query?'+urllib.parse.urlencode(params)
        with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'DataMiningStudentProject/1.0'}),timeout=60) as r: js=json.load(r)
        rows=[]
        for f in js.get('features',[]):
            p=f.get('properties',{}); c=f.get('geometry',{}).get('coordinates',[None,None,None])
            rows.append({'event_id':f.get('id'),'time':p.get('time'),'longitude':c[0],'latitude':c[1],'depth_km':c[2],'magnitude':p.get('mag'),'place':p.get('place')})
        d=pd.DataFrame(rows); d['time']=pd.to_datetime(d.time,unit='ms',utc=True); d.to_csv(OUT/'dataset.csv',index=False); return d, url
    if kind=='association':
        path=Path('data'); files=list(path.glob('*.csv')) if path.exists() else []
        if not files: raise FileNotFoundError('Download the assigned Kaggle food-delivery CSV and save it under data/ before running. Review README.md for the required order and item columns.')
        d=pd.read_csv(files[0]); return d, PROJECT['dataset_url']
    from ucimlrepo import fetch_ucirepo
    ds=fetch_ucirepo(id=PROJECT['uci_id'])
    X=ds.data.features.copy(); y=ds.data.targets
    d=X.copy()
    if y is not None and len(y.columns) and PROJECT['kind'] in ('classification','regression'):
        for col in y.columns: d[col]=y[col].values
    d.to_csv(OUT/'dataset.csv',index=False)
    return d, PROJECT['dataset_url']

def clean_xy(d):
    target=PROJECT.get('target') or ''
    # UCI metadata target names can vary by case; prefer configured target, then last column.
    if not target or target not in d.columns: target=d.columns[-1] if PROJECT['kind'] in ('classification','regression') else ''
    if PROJECT['kind'] in ('classification','regression'):
        d=d.replace(['?','NA','na',''],np.nan).dropna(subset=[target]).copy()
        y=d.pop(target); X=d.select_dtypes(include='number').join(d.select_dtypes(exclude='number'))
        return X,y,target
    X=d.select_dtypes(include='number').copy()
    # Exclude identifiers and outcome-like or timestamp columns; earthquake location is handled on a sphere.
    X=X.drop(columns=[c for c in X if c.lower() in ('id','event_id')],errors='ignore')
    if PROJECT['kind']=='earthquake':
        lat=np.radians(d.latitude); lon=np.radians(d.longitude)
        X=pd.DataFrame({'x':np.cos(lat)*np.cos(lon),'y':np.cos(lat)*np.sin(lon),'z':np.sin(lat),'magnitude':d.magnitude,'depth_km':d.depth_km})
    return X,None,''

def preprocessor(X,scale=True):
    nums=X.select_dtypes(include='number').columns.tolist(); cats=[c for c in X.columns if c not in nums]
    num=Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler() if scale else 'passthrough')])
    cat=Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore'))])
    return ColumnTransformer([('num',num,nums),('cat',cat,cats)])

def classification(X,y):
    y=pd.Series(y).astype(str); le=LabelEncoder(); yy=le.fit_transform(y)
    # Manageable reproducible stratified subset for the very large Covertype catalog.
    if len(X)>12000:
        X,_,yy,_=train_test_split(X,yy,train_size=12000,random_state=RNG,stratify=yy)
    Xtr,Xte,ytr,yte=train_test_split(X,yy,test_size=.25,random_state=RNG,stratify=yy)
    results={}; best=None; bestscore=-1
    for model_name in PROJECT['models']:
        key=model_name.lower()
        estimator={'decision tree':DecisionTreeClassifier(max_depth=12,class_weight='balanced',random_state=RNG),
          'random forest':RandomForestClassifier(n_estimators=120,max_depth=18,class_weight='balanced_subsample',n_jobs=-1,random_state=RNG),
          'k-nn':KNeighborsClassifier(n_neighbors=5), 'svm':SVC(C=1,kernel='rbf',class_weight='balanced')}.get(key)
        if estimator is None: continue
        scale=key in ('k-nn','svm')
        pipe=Pipeline([('prep',preprocessor(X,scale)),('model',estimator)])
        # A compact model setting comparison; 3-fold CV on sampled data for time-bounded execution.
        cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=RNG)
        scores=cross_val_score(pipe,Xtr,ytr,cv=cv,scoring='f1_weighted',n_jobs=1)
        pipe.fit(Xtr,ytr); pred=pipe.predict(Xte)
        acc=accuracy_score(yte,pred); pr,re,f1,_=precision_recall_fscore_support(yte,pred,average='weighted',zero_division=0)
        results[model_name]={'cv_f1_weighted_mean':float(scores.mean()),'cv_f1_weighted_std':float(scores.std()),'accuracy':float(acc),'precision_weighted':float(pr),'recall_weighted':float(re),'f1_weighted':float(f1),'classification_report':classification_report(yte,pred,target_names=le.classes_,zero_division=0,output_dict=True)}
        disp=ConfusionMatrixDisplay(confusion_matrix(yte,pred),display_labels=le.classes_)
        fig,ax=plt.subplots(figsize=(7,6)); disp.plot(ax=ax,xticks_rotation=45,colorbar=False); ax.set_title(model_name); fig.tight_layout(); fig.savefig(OUT/('confusion_'+re.sub(r'\W+','_',key)+'.png'),dpi=140); plt.close(fig)
        if f1>bestscore: bestscore=f1; best=(model_name,pipe,pred,yte)
    return results, Xte, best

def regression(X,y):
    y=pd.to_numeric(y,errors='coerce'); keep=y.notna(); X=X.loc[keep]; y=y.loc[keep]
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=RNG)
    results={}; predictions={}
    for k in [3,5,7,9,11]:
        pipe=Pipeline([('prep',preprocessor(X,True)),('model',KNeighborsRegressor(n_neighbors=k))]); pipe.fit(Xtr,ytr); p=pipe.predict(Xte)
        results[str(k)]={'mae':float(mean_absolute_error(yte,p)),'rmse':float(np.sqrt(mean_squared_error(yte,p))),'r2':float(r2_score(yte,p))}; predictions[k]=p
    bestk=min(results,key=lambda k:results[k]['rmse']); p=predictions[int(bestk)]
    fig,ax=plt.subplots(figsize=(6,5)); ax.scatter(yte,p,alpha=.55); lim=[min(yte.min(),p.min()),max(yte.max(),p.max())]; ax.plot(lim,lim,'r--'); ax.set(xlabel='Actual',ylabel='Predicted',title=f'K-NN regression (k={bestk})'); fig.tight_layout(); fig.savefig(OUT/'actual_vs_predicted.png',dpi=150); plt.close(fig)
    return {'by_k':results,'selected_k':int(bestk)},None,None

def kmedians(X,k=4,max_iter=100):
    rng=np.random.default_rng(RNG); centers=X[rng.choice(len(X),k,replace=False)].copy()
    for _ in range(max_iter):
        labels=np.abs(X[:,None,:]-centers[None,:,:]).sum(axis=2).argmin(axis=1)
        new=centers.copy()
        for j in range(k):
            if np.any(labels==j): new[j]=np.median(X[labels==j],axis=0)
        if np.allclose(new,centers): break
        centers=new
    return labels

def clustering(X):
    X=X.replace([np.inf,-np.inf],np.nan).dropna(axis=1,how='all')
    X=X.fillna(X.median(numeric_only=True)).select_dtypes(include='number')
    if len(X)>3000: X=X.sample(3000,random_state=RNG)
    Z=StandardScaler().fit_transform(X); k=4; labs={}
    for method in PROJECT['models']:
        if method=='K-Means': labs[method]=KMeans(n_clusters=k,n_init=20,random_state=RNG).fit_predict(Z)
        elif method=='Agglomerative': labs[method]=AgglomerativeClustering(n_clusters=k,linkage='ward').fit_predict(Z)
        elif method=='K-Medians': labs[method]=kmedians(Z,k)
    result={}; fig,axes=plt.subplots(1,len(labs),figsize=(6*len(labs),5),squeeze=False)
    for ax,(method,lab) in zip(axes[0],labs.items()):
        sil=float(silhouette_score(Z,lab,sample_size=min(1200,len(Z)),random_state=RNG))
        result[method]={'silhouette':sil,'cluster_sizes':pd.Series(lab).value_counts().sort_index().to_dict()}
        if Z.shape[1]>=2: ax.scatter(Z[:,0],Z[:,1],c=lab,s=9,cmap='tab10',alpha=.6)
        ax.set(title=f'{method} (silhouette={sil:.3f})',xlabel='Scaled feature 1',ylabel='Scaled feature 2')
    fig.tight_layout(); fig.savefig(OUT/'cluster_comparison.png',dpi=150); plt.close(fig)
    return result,None,None

def association(d):
    from mlxtend.preprocessing import TransactionEncoder
    from mlxtend.frequent_patterns import apriori, association_rules
    # Infer an item field and order id field from common headers; edit config if the CSV uses other names.
    low={str(c).lower():c for c in d.columns}
    order=next((low[c] for c in low if any(k in c for k in ['order_id','orderid','transaction','cart_id'])),None)
    item=next((low[c] for c in low if any(k in c for k in ['item','product','menu','food','dish'])),None)
    if not order or not item: raise ValueError(f'Could not infer order and item fields from {list(d.columns)}. Edit project.py association() field selection for this CSV.')
    baskets=d.dropna(subset=[order,item]).groupby(order)[item].apply(lambda s:list(map(str,s.unique())))
    te=TransactionEncoder(); arr=te.fit(baskets).transform(baskets); hot=pd.DataFrame(arr,columns=te.columns_)
    freq=apriori(hot,min_support=.02,use_colnames=True); rules=association_rules(freq,metric='confidence',min_threshold=.2).sort_values(['lift','confidence'],ascending=False)
    freq.assign(items=freq.itemsets.map(lambda s:', '.join(sorted(s)))).drop(columns='itemsets').to_csv(OUT/'frequent_itemsets.csv',index=False)
    rules.head(30).to_csv(OUT/'top_rules.csv',index=False)
    return {'orders':len(baskets),'frequent_itemsets':len(freq),'top_rules':rules.head(10).assign(antecedents=rules.antecedents.astype(str),consequents=rules.consequents.astype(str)).to_dict('records')},None,None

def write_report(summary):
    (OUT/'results.json').write_text(json.dumps(summary,indent=2,default=str),encoding='utf-8')
    st=getSampleStyleSheet(); doc=SimpleDocTemplate(str(OUT/'project_report.pdf'),pagesize=letter,leftMargin=.65*inch,rightMargin=.65*inch)
    story=[Paragraph(PROJECT['title'],st['Title']),Paragraph(f"{PROJECT['student']} | {PROJECT['registration']} | {PROJECT['project_id']}",st['Heading2'])]
    sections=[('Introduction',PROJECT['objective']),('Problem Statement',PROJECT['objective']),('Project Objectives','Document the dataset, preprocess it appropriately, implement the assigned methods, evaluate results and interpret limitations.'),('Dataset Description and Source',f"{PROJECT['dataset']} — {PROJECT['dataset_url']}. The downloaded or retrieved records and exact counts are recorded in results.json."),('Data Preprocessing','The program checks missing values and duplicate records, imputes numerical and categorical predictors, encodes categories and scales distance/margin based methods.'),('Exploratory Data Analysis','Inspect dataset.csv and generated plots. Do not infer beyond the available fields and sampled records.'),('Methodology and Algorithms',', '.join(PROJECT['models'])+'. Settings and preprocessing are documented in project.py.'),('Python Implementation','See project.py and the executable notebook.'),('Results and Performance Evaluation',json.dumps(summary.get('results',{}),indent=2,default=str)),('Discussion and Findings','Interpret the generated metrics, plots and class or cluster profiles. This analysis is descriptive and limited to this dataset and sampling design.'),('Limitations','Dataset measurement and sampling limits apply. Performance metrics do not establish causality. Any clinical, safety, or operational interpretation must stay within the stated project objective.'),('Conclusion','Summarize only findings supported by the generated evaluation.'),('References',PROJECT['dataset_url'])]
    for h,b in sections: story += [Paragraph(h,st['Heading1']),Paragraph(str(b).replace('&','&amp;').replace('<','&lt;').replace('>','&gt;').replace('\n','<br/>'),st['BodyText']),Spacer(1,6)]
    for p in OUT.glob('*.png'): story.append(Image(str(p),width=6.4*inch,height=4.2*inch)); story.append(Spacer(1,8))
    doc.build(story)

def main():
    d,source=fetch_data(); initial=len(d); d=d.drop_duplicates().copy()
    X,y,target=clean_xy(d)
    if PROJECT['kind']=='classification': result,_,_=classification(X,y)
    elif PROJECT['kind']=='regression': result,_,_=regression(X,y)
    elif PROJECT['kind']=='clustering': result,_,_=clustering(X)
    elif PROJECT['kind']=='earthquake': result,_,_=clustering(X)
    elif PROJECT['kind']=='association': result,_,_=association(d)
    summary={'student':PROJECT['student'],'project_id':PROJECT['project_id'],'dataset':PROJECT['dataset'],'source':source,'original_rows':initial,'rows_after_duplicate_removal':len(d),'target':target,'features':list(X.columns),'results':result}
    write_report(summary); print(json.dumps(summary,indent=2,default=str))
if __name__=='__main__': main()
'''

def folder_name(p):
    stem=re.sub(r'[^A-Za-z0-9]+','',p['name'])
    return f"{stem}_{p['reg'][-4:]}"

def report_starter(p,folder):
    styles=getSampleStyleSheet(); path=folder/'project_report.pdf'
    doc=SimpleDocTemplate(str(path),pagesize=letter,leftMargin=.65*inch,rightMargin=.65*inch)
    story=[Paragraph(p['title'],styles['Title']),Paragraph(f"{p['name']} | {p['reg']} | {p.get('project_id','')}",styles['Heading2']),
      Paragraph('DATA MINING — FINAL INDIVIDUAL PROJECT',styles['Normal']),Spacer(1,14),
      Paragraph('Project report starter',styles['Heading1']),Paragraph('This PDF is a structured starter. Run project.py after obtaining the assigned dataset to generate the final report with actual result metrics and figures in project_outputs/project_report.pdf. Do not submit this starter as if it contained empirical results.',styles['BodyText'])]
    for h,b in [('Introduction',p['objective']),('Problem Statement',p['objective']),('Project Objectives','Document the source data, preprocess it, implement and compare the assigned methods, evaluate the output, and explain limitations.'),('Dataset Description and Source',p['dataset']+' — '+p['url']),('Data Preprocessing','To be documented from the execution output and inspected dataset.'),('Exploratory Data Analysis','Add observations from generated output.'),('Methodology and Algorithms',', '.join(p['models'])),('Python Implementation','See project.py and earthquake_clustering.ipynb.'),('Results and Performance Evaluation','Pending a successful run; see project_outputs/results.json and figures.'),('Discussion and Findings','Complete after examining the observed outputs; avoid unsupported interpretations.'),('Limitations','Discuss sampling, data quality, feature choices and limitations of the selected algorithms.'),('Conclusion','Complete after reviewing the actual metrics and plots.'),('References',p['url'])]:
        story += [Paragraph(h,styles['Heading2']),Paragraph(b.replace('&','&amp;'),styles['BodyText']),Spacer(1,5)]
    doc.build(story)

def main():
    known={'24PWDSC0146':'DS-A27','24PWDSC0147':'DS-I17','24PWDSC0154':'DS-A30','24PWDSC0162':'DS-I19','24PWDSC0168':'DS-I20','24PWDSC0171':'DS-G08','24PWDSC0174':'DS-G10','24PWDSC0175':'DS-A37','24PWDSC0179':'DS-G12','24PWDSC0181':'DS-A39','24PWDSC0183':'DS-I22','24PWDSC0184':'DS-G14','24PWDSC0186':'DS-I24','24PWDSC0187':'DS-I25','24PWDSC0188':'DS-I26','24PWDSC0161':'DS-A34'}
    ROOT.mkdir(exist_ok=True)
    index=['# Data Mining project folders','',f'{len(PROJECTS)} individual project packages. Each folder includes a personalized source script, notebook, README, requirements, and PDF report starter. The completed PDF, charts, and metrics are generated under `project_outputs/` after a successful data run.','', '| Folder | Project ID | Student | Assigned project |','|---|---|---|---|']
    for i,p in enumerate(PROJECTS):
        p['project_id']=known[p['reg']]
        p['student']=p['name']; p['registration']=p['reg']; p['dataset_url']=p['url']; p['uci_id']=p['uid']
        folder=ROOT/folder_name(p); folder.mkdir(parents=True,exist_ok=True)
        (folder/'config.py').write_text('PROJECT = '+repr(p)+'\n',encoding='utf-8')
        (folder/'project.py').write_text(RUNNER,encoding='utf-8')
        (folder/'requirements.txt').write_text('pandas\nnumpy\nmatplotlib\nscikit-learn\nucimlrepo\nmlxtend\nreportlab\njupyter\n',encoding='utf-8')
        readme=f"# {p['title']}\n\n**Student:** {p['name']} ({p['reg']})  \n**Project ID:** {p['project_id']}\n\n## Objective\n{p['objective']}\n\n## Dataset\n{p['dataset']}\n\nSource: {p['url']}\n\nUCI datasets are retrieved by `ucimlrepo` in project.py. Internet access is needed on first run. Food delivery data is distributed through Kaggle; place its CSV under `data/` and ensure the file includes identifiable order and item/product columns.\n\n## Run\nInstall `requirements.txt`, then run `python project.py`. Open `{folder_name(p)}.ipynb` and run all cells for the notebook workflow. Outputs and the completed results-based PDF report are written under `project_outputs/`. The included `project_report.pdf` is a starter until that run completes.\n\n## Assigned methods\n{', '.join(p['models'])}. Review `config.py` and `project.py`; explain every step in your own words for the viva. AI-assisted code/report preparation must be acknowledged as required by the course.\n"
        (folder/'README.md').write_text(readme,encoding='utf-8')
        nb={'cells':[{'cell_type':'markdown','metadata':{},'source':[f"# {p['title']}\n",f"**{p['name']} · {p['reg']} · {p['project_id']}**\n","\n",p['objective']+"\n","\n","Read README.md before running. The notebook uses the accompanying Python source; internet access or the assigned local CSV is required."]},{'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':['%run project.py\n']},{'cell_type':'markdown','metadata':{},'source':['## Review and interpretation\n','Inspect project_outputs/results.json and all generated figures. Complete the report discussion with findings supported by the actual output. Prepare to explain preprocessing, algorithms, evaluation metrics, and limitations independently.']}], 'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.12'}},'nbformat':4,'nbformat_minor':5}
        (folder/(folder_name(p)+'.ipynb')).write_text(json.dumps(nb,indent=1),encoding='utf-8')
        report_starter(p,folder)
        if p['kind']=='association': (folder/'data').mkdir(exist_ok=True); (folder/'data'/'PUT_KAGGLE_CSV_HERE.txt').write_text('Place the Kaggle dataset CSV in this folder.\n',encoding='utf-8')
        index.append(f"| `{folder.name}` | {p['project_id']} | {p['name']} | {p['title']} |")
    (ROOT/'INDEX.md').write_text('\n'.join(index)+'\n',encoding='utf-8')
    print(f'Created {len(PROJECTS)} student folders at {ROOT}')
if __name__=='__main__': main()
