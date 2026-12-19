import streamlit as st
import pandas as pd
import plotly.express as px
from analysis import load_data, build_profiles, fit_segments, make_recommendations

st.set_page_config(page_title='EduPro | Learner Intelligence',page_icon='🎓',layout='wide')
st.title('🎓 EduPro Learner Intelligence')
st.caption('Student segmentation and personalized course recommendations')
users,courses,tx=load_data()
profiles,details=build_profiles(users,courses,tx)
profiles,features,scores,validation=fit_segments(profiles)

# Header metrics
c1,c2,c3,c4=st.columns(4)
c1.metric('Learners with transactions',f'{len(profiles):,}')
c2.metric('Courses in catalogue',f'{len(courses):,}')
c3.metric('Transactions',f'{len(tx):,}')
c4.metric('Demographic matches',f"{profiles.Age.notna().sum():,} / {len(profiles):,}")

with st.expander('Data coverage note',expanded=False):
    st.warning('Only 12 of the 25 distinct learner IDs in Transactions match the 99 IDs in Users. Segmentation therefore uses transaction behaviour for 25 learners; demographic fields are shown only where a valid ID match exists. This is a source-data join limitation, not an inferred demographic value.')

seg_summary=profiles.groupby('cluster').agg(Learners=('UserID','count'),Avg_courses=('total_courses','mean'),Avg_spend=('avg_spend','mean'),Avg_rating=('avg_course_rating','mean'),Category_diversity=('diversity_score','mean'),Advanced_ratio=('advanced_ratio','mean')).reset_index()
seg_summary['Segment']=seg_summary.cluster.map(lambda x:f'Segment {x+1}')

st.subheader('Segment overview')
left,right=st.columns([1,1])
with left:
    fig=px.bar(seg_summary,x='Segment',y='Learners',color='Segment',title='Learners by segment',text='Learners')
    st.plotly_chart(fig,use_container_width=True)
with right:
    fig=px.scatter(profiles,x='total_courses',y='avg_spend',color=profiles.cluster.map(lambda x:f'Segment {x+1}'),size='diversity_score',hover_data=['UserID','preferred_category'],title='Learner behaviour map',labels={'total_courses':'Courses enrolled','avg_spend':'Average spend'})
    st.plotly_chart(fig,use_container_width=True)
st.dataframe(seg_summary.drop(columns=['cluster']).round(2),use_container_width=True,hide_index=True)

st.subheader('Learner profile explorer')
learner_ids=sorted(profiles.UserID.unique())
selected=st.selectbox('Select learner ID',learner_ids)
p=profiles.loc[profiles.UserID==selected].iloc[0]
seg_name=f'Segment {int(p.cluster)+1}'
a,b,c,d=st.columns(4)
a.metric('Assigned segment',seg_name)
b.metric('Courses enrolled',int(p.total_courses))
c.metric('Average spend',f'{p.avg_spend:,.2f}')
d.metric('Category diversity',int(p.diversity_score))
st.write(f"**Preferred category:** {p.preferred_category}  |  **Preferred level:** {p.preferred_level}  |  **Average enrolled-course rating:** {p.avg_course_rating:.2f}/5")
if pd.notna(p.Age): st.write(f"**Age:** {int(p.Age)}  |  **Gender:** {p.Gender}")
else: st.caption('Demographic details unavailable because this learner ID does not match the Users sheet.')

st.subheader('Personalized course recommendations')
recs=make_recommendations(selected,profiles,details,courses,top_n=20)
cat_opts=['All']+sorted(recs.CourseCategory.dropna().unique().tolist())
level_opts=['All']+sorted(recs.CourseLevel.dropna().unique().tolist())
f1,f2=st.columns(2)
with f1: cat=st.selectbox('Filter by category',cat_opts)
with f2: level=st.selectbox('Filter by level',level_opts)
if cat!='All': recs=recs[recs.CourseCategory==cat]
if level!='All': recs=recs[recs.CourseLevel==level]
show=recs[['CourseName','CourseCategory','CourseType','CourseLevel','CoursePrice','CourseRating','segment_enrollments','recommendation_score']].head(8).copy()
show=show.rename(columns={'CourseName':'Course','CourseCategory':'Category','CourseType':'Type','CourseLevel':'Level','CoursePrice':'Price','CourseRating':'Rating','segment_enrollments':'Segment enrollments','recommendation_score':'Relevance score'})
st.dataframe(show.round(2),use_container_width=True,hide_index=True)
st.caption('Ranking is a transparent heuristic, not a trained relevance model: 40% category match, 20% preferred-level match, 25% course rating and 15% within-segment popularity. It excludes courses the learner has already enrolled in.')

st.subheader('Segment comparison')
metric=st.selectbox('Compare segments by',['Avg_courses','Avg_spend','Avg_rating','Category_diversity','Advanced_ratio'])
fig=px.bar(seg_summary,x='Segment',y=metric,color='Segment',title=f'Segment comparison: {metric.replace("_"," ").title()}')
st.plotly_chart(fig,use_container_width=True)

st.subheader('Cluster validation')
if scores:
    v=pd.DataFrame({'Number of clusters':[f'k={k}' for k in scores],'Silhouette score':list(scores.values())})
    st.dataframe(v.round(3),hide_index=True,use_container_width=True)
    st.caption(f"Silhouette scores are modest; treat the segments as exploratory. Selected k={validation['selected_k']}; hierarchical silhouette={validation['hierarchical_silhouette']:.3f}; K-Means / hierarchical agreement (ARI)={validation['agreement_ari']:.3f}. The transaction-linked sample contains only 25 learners.")
else: st.info('Not enough distinct learner profiles to calculate silhouette score.')

st.download_button('Download learner profiles (CSV)',profiles.to_csv(index=False).encode('utf-8'),file_name='edupro_learner_profiles.csv',mime='text/csv')
st.download_button('Download segment summary (CSV)',seg_summary.to_csv(index=False).encode('utf-8'),file_name='edupro_segment_summary.csv',mime='text/csv')
st.caption('EduPro analytics prototype | Built for educational exploration. No personal names or email addresses are used.')
