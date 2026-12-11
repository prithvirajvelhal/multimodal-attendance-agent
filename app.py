import streamlit as st
import cv2
import numpy as np
import pandas as pd
import tempfile, os, wave
from collections import defaultdict

st.set_page_config(page_title='SkillWallet | Classroom Insights', page_icon='🎓', layout='wide')
st.title('Multimodal Attendance & Engagement Agent')
st.caption('Privacy-conscious classroom analytics • Recorded session prototype')
st.info('Face tracks are anonymous and local to a session. Motion and audio are activity proxies, not measures of attention or learning. No identity recognition is performed.')
video = st.file_uploader('Upload classroom video', type=['mp4','avi','mov','webm'])
audio = st.file_uploader('Optional synchronized classroom audio (PCM WAV)', type=['wav'])
threshold = st.slider('Minimum sustained presence (seconds)', 1, 15, 3)
limit = st.slider('Maximum analysis duration (seconds)', 15, 180, 60)

def analyze_video(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    if not np.isfinite(fps) or fps <= 0: fps = 25
    stride = max(1, round(fps/3)); dt = stride/fps
    detector = cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
    tracks = {}; next_id = 1; rows=[]; counts=defaultdict(int); last_frame=None; prev=None; i=0
    while i/fps < limit:
        ok, frame=cap.read()
        if not ok: break
        if i%stride: i+=1; continue
        t=i/fps
        scale=min(1,640/frame.shape[1]); frame=cv2.resize(frame,None,fx=scale,fy=scale)
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        faces=detector.detectMultiScale(gray,1.15,5,minSize=(30,30))
        used=set()
        for x,y,w,h in faces:
            center=np.array([x+w/2,y+h/2]); candidates=[(np.linalg.norm(center-v[0]),k) for k,v in tracks.items() if k not in used and t-v[1]<=2]
            dist,k=min(candidates,default=(float('inf'),None))
            if dist>max(45,w): k=next_id; next_id+=1
            tracks[k]=(center,t); used.add(k); counts[k]+=1
            cv2.rectangle(frame,(x,y),(x+w,y+h),(40,190,80),2); cv2.putText(frame,f'Track {k}',(x,max(15,y-5)),cv2.FONT_HERSHEY_SIMPLEX,.45,(40,190,80),1)
        motion=0 if prev is None else float(np.mean(cv2.absdiff(gray,prev))/255*100)
        prev=gray; rows.append({'second':round(t,2),'visible_faces':len(faces),'motion_index':round(motion,2)}); last_frame=frame; i+=1
    cap.release()
    attendance=pd.DataFrame([{'anonymous_track':k,'observed_seconds':round(n*dt,2),'status':'Present' if n*dt>=threshold else 'Brief detection'} for k,n in counts.items()],columns=['anonymous_track','observed_seconds','status'])
    return pd.DataFrame(rows),attendance,last_frame

def analyze_audio(file):
    file.seek(0)
    with wave.open(file,'rb') as wav:
        rate=wav.getframerate(); channels=wav.getnchannels(); width=wav.getsampwidth()
        if width!=2: raise ValueError('Use 16-bit PCM WAV audio.')
        rows=[]
        for sec in range(limit):
            raw=wav.readframes(rate)
            if not raw: break
            samples=np.frombuffer(raw,dtype='<i2').astype(float)/32768
            rms=float(np.sqrt(np.mean(samples**2)))
            rows.append({'second':sec,'audio_rms':round(rms,4)})
        return pd.DataFrame(rows)

if st.button('Analyze session',type='primary',disabled=video is None and audio is None):
    activity=pd.DataFrame(); attendance=pd.DataFrame(); sound=pd.DataFrame(); frame=None
    if video:
        with tempfile.NamedTemporaryFile(delete=False,suffix=os.path.splitext(video.name)[1]) as tmp:
            tmp.write(video.getbuffer()); path=tmp.name
        try:
            with st.spinner('Analyzing frames…'): activity,attendance,frame=analyze_video(path)
        finally: os.unlink(path)
    if audio:
        try: sound=analyze_audio(audio)
        except Exception as e: st.error(f'Audio could not be analyzed: {e}')
    st.session_state['results']=(activity,attendance,sound,frame)
if 'results' in st.session_state:
    activity,attendance,sound,frame=st.session_state['results']
    if activity.empty and sound.empty: st.error('No readable data found.')
    else:
        a,b,c=st.columns(3)
        a.metric('Sustained anonymous tracks',int((attendance.status=='Present').sum()) if not attendance.empty else 0)
        b.metric('Peak visible faces',int(activity.visible_faces.max()) if not activity.empty else 'N/A')
        c.metric('Audio analyzed',f'{len(sound)} s' if not sound.empty else 'Not supplied')
        if not activity.empty:
            st.subheader('Attendance estimates'); st.dataframe(attendance,use_container_width=True)
            st.download_button('Download attendance CSV',attendance.to_csv(index=False),'attendance.csv','text/csv')
            st.subheader('Session activity'); st.line_chart(activity.set_index('second'))
            st.download_button('Download session CSV',activity.to_csv(index=False),'session.csv','text/csv')
            if frame is not None: st.image(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB),caption='Final analyzed frame with anonymous detections')
        if not sound.empty:
            st.subheader('Audio activity'); st.line_chart(sound.set_index('second')); st.download_button('Download audio CSV',sound.to_csv(index=False),'audio.csv','text/csv')
        st.subheader('Teaching suggestions (rule-based prototype)')
        if not activity.empty and activity.visible_faces.mean()==0: st.write('• Check camera placement or lighting; no faces were detected.')
        elif not activity.empty and activity.motion_index.mean()<2: st.write('• Consider a short interactive check-in if the class appears unusually still. Verify with students first.')
        if not sound.empty and sound.audio_rms.mean()<.02: st.write('• Check microphone levels or invite questions if appropriate.')
        st.write('• Review activity trends alongside classroom context; do not grade students using these metrics.')
        st.caption('Limitations: centroid tracking can lose or duplicate tracks; face visibility is not verified attendance. No head-pose, speaker recognition, or generative AI integration yet.')
else:
    st.markdown('### How it works\n1. Upload a short classroom video or WAV audio.\n2. Run analysis to extract anonymous face tracks and activity signals.\n3. Review charts, suggestions and downloadable CSV reports.')
