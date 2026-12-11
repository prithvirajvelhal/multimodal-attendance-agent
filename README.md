# Multimodal Attendance & Engagement Agent
A working prototype for SkillWallet. Analyzes uploaded classroom recordings with OpenCV face detection and centroid tracking, motion activity, optional synchronized 16-bit PCM WAV audio RMS, CSV exports and rule-based teaching suggestions. No biometric identification or actual engagement classification. Tracks can duplicate or disappear. Use only consented recordings. Processing happens on the host; a cloud deployment is not offline or device-local.

## Run locally
```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
## Deploy
Create a public GitHub repository, upload app.py, requirements.txt and README.md to its root, then deploy from https://share.streamlit.io/ using app.py as the entrypoint. Copy the actual deployed URL to SkillWallet's Add Demo Link and the repository URL to Add Github Link.

## Scope
Recorded video and separate WAV audio supported. Live camera, robust identity tracking, head pose, generative AI/Gemini, automatic audio extraction, and persistent storage are future work. Teaching suggestions use deterministic rules, not an LLM. This is a prototype, not a validated attendance system.
