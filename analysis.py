"""EduPro learner segmentation and course recommendation pipeline."""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
OUT=ROOT/'reports'
OUT.mkdir(exist_ok=True)

def load_data():
    users=pd.read_csv(DATA/'users.csv')
    courses=pd.read_csv(DATA/'courses.csv')
    tx=pd.read_csv(DATA/'transactions.csv')
    # Retain only fields needed for analysis; do not use names or emails.
    users=users[['UserID','Age','Gender']].copy()
    courses['CoursePrice']=pd.to_numeric(courses.CoursePrice,errors='coerce').fillna(0)
    courses['CourseDuration']=pd.to_numeric(courses.CourseDuration,errors='coerce')
    courses['CourseRating']=pd.to_numeric(courses.CourseRating,errors='coerce')
    tx['Amount']=pd.to_numeric(tx.Amount,errors='coerce').fillna(0)
    tx['TransactionDate']=pd.to_datetime(tx.TransactionDate,dayfirst=True,errors='coerce')
    return users,courses,tx

def build_profiles(users,courses,tx):
    d=tx.merge(courses,on='CourseID',how='left',validate='many_to_one')
    agg=d.groupby('UserID').agg(
        total_courses=('CourseID','nunique'),
        total_transactions=('TransactionID','count'),
        avg_spend=('Amount','mean'),
        total_spend=('Amount','sum'),
        avg_course_rating=('CourseRating','mean'),
        diversity_score=('CourseCategory','nunique'),
        first_enrollment=('TransactionDate','min'),
        last_enrollment=('TransactionDate','max'),
        beginner_count=('CourseLevel',lambda x:(x=='Beginner').sum()),
        intermediate_count=('CourseLevel',lambda x:(x=='Intermediate').sum()),
        advanced_count=('CourseLevel',lambda x:(x=='Advanced').sum()),
    ).reset_index()
    agg['beginner_ratio']=agg.beginner_count/agg.total_courses.clip(lower=1)
    agg['intermediate_ratio']=agg.intermediate_count/agg.total_courses.clip(lower=1)
    agg['advanced_ratio']=agg.advanced_count/agg.total_courses.clip(lower=1)
    agg['learning_depth_index']=agg.advanced_ratio-agg.beginner_ratio
    agg['enrollment_span_days']=(agg.last_enrollment-agg.first_enrollment).dt.days.fillna(0)
    agg['enrollment_frequency']=agg.total_transactions/(agg.enrollment_span_days.clip(lower=1)/30+1)
    pref=d.groupby(['UserID','CourseCategory']).size().rename('n').reset_index()
    preferred=pref.sort_values(['UserID','n','CourseCategory'],ascending=[True,False,True]).drop_duplicates('UserID').set_index('UserID').CourseCategory
    agg['preferred_category']=agg.UserID.map(preferred)
    pref_level=d.groupby(['UserID','CourseLevel']).size().rename('n').reset_index()
    preferred_level=pref_level.sort_values(['UserID','n','CourseLevel'],ascending=[True,False,True]).drop_duplicates('UserID').set_index('UserID').CourseLevel
    agg['preferred_level']=agg.UserID.map(preferred_level)
    profiles=agg.merge(users,on='UserID',how='left',validate='one_to_one')
    return profiles,d

def fit_segments(profiles):
    features=['total_courses','avg_spend','total_spend','avg_course_rating','diversity_score','beginner_ratio','intermediate_ratio','advanced_ratio','learning_depth_index','enrollment_frequency']
    X=profiles[features].replace([np.inf,-np.inf],np.nan)
    X=X.fillna(X.median()).fillna(0)
    scaler=StandardScaler()
    Z=scaler.fit_transform(X)
    scores={}
    max_k=min(3,len(profiles)-1)
    for k in range(2,max_k+1):
        labels=KMeans(n_clusters=k,random_state=42,n_init=20).fit_predict(Z)
        if len(set(labels))>1: scores[k]=silhouette_score(Z,labels)
    # With only 25 transaction-linked learners, prefer a compact 2-3 segment model.
    best=max(scores,key=scores.get) if scores else 2
    best=min(best,3)
    model=KMeans(n_clusters=best,random_state=42,n_init=20)
    profiles=profiles.copy(); profiles['cluster']=model.fit_predict(Z)
    # Hierarchical clustering is used as a validation comparison at the selected k.
    from sklearn.metrics import adjusted_rand_score
    hier=AgglomerativeClustering(n_clusters=best,linkage='ward').fit_predict(Z)
    validation={'selected_k':best,'kmeans_silhouette':scores.get(best,float('nan')),'hierarchical_silhouette':silhouette_score(Z,hier) if len(set(hier))>1 else float('nan'),'agreement_ari':adjusted_rand_score(profiles['cluster'],hier)}
    return profiles,features,scores,validation

def make_recommendations(user_id,profiles,details,courses,top_n=8):
    row=profiles.loc[profiles.UserID==user_id]
    if row.empty: return pd.DataFrame()
    row=row.iloc[0]
    seen=set(details.loc[details.UserID==user_id,'CourseID'])
    seg_users=set(profiles.loc[profiles.cluster==row.cluster,'UserID'])
    seg=details[details.UserID.isin(seg_users)]
    popularity=seg.groupby('CourseID').size().rename('segment_enrollments')
    prefcat=row.preferred_category
    # Transparent weighted ranking: category match, course rating, cluster popularity, level match.
    rec=courses[~courses.CourseID.isin(seen)].copy()
    rec=rec.merge(popularity,on='CourseID',how='left')
    rec['segment_enrollments']=rec.segment_enrollments.fillna(0)
    rec['category_match']=(rec.CourseCategory==prefcat).astype(int)
    rec['level_match']=(rec.CourseLevel==row.preferred_level).astype(int)
    rec['rating_norm']=rec.CourseRating.fillna(courses.CourseRating.median())/5
    max_pop=max(1,rec.segment_enrollments.max())
    rec['popularity_norm']=rec.segment_enrollments/max_pop
    rec['recommendation_score']=100*(0.40*rec.category_match+0.20*rec.level_match+0.25*rec.rating_norm+0.15*rec.popularity_norm)
    return rec.sort_values(['recommendation_score','CourseRating'],ascending=False).head(top_n)

if __name__=='__main__':
    users,courses,tx=load_data(); profiles,details=build_profiles(users,courses,tx); profiles,features,scores,validation=fit_segments(profiles)
    profiles.to_csv(OUT/'learner_profiles.csv',index=False)
    profiles.groupby('cluster').agg(learners=('UserID','count'),avg_courses=('total_courses','mean'),avg_spend=('avg_spend','mean'),avg_rating=('avg_course_rating','mean'),avg_diversity=('diversity_score','mean'),avg_advanced_ratio=('advanced_ratio','mean')).to_csv(OUT/'segment_summary.csv')
    pd.DataFrame([{'k':k,'kmeans_silhouette':v} for k,v in scores.items()]).to_csv(OUT/'cluster_validation.csv',index=False)
    pd.DataFrame([validation]).to_csv(OUT/'hierarchical_validation.csv',index=False)
    print('profiles',len(profiles),'matched demographics',profiles.Age.notna().sum(),'clusters',profiles.cluster.nunique(),'scores',scores,'validation',validation)
    print(profiles.groupby('cluster').agg(n=('UserID','count'),courses=('total_courses','mean'),spend=('avg_spend','mean'),diversity=('diversity_score','mean'),advanced=('advanced_ratio','mean')))
