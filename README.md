---
title: Lip reader
emoji: 👄
sdk: gradio
sdk_version: 6.33.1
app_file: app.py
python_version: "3.10"
---
<!-- Hugging Face header above is for a Gradio Space. For a Docker Space use `sdk: docker` + `app_port: 7860` instead. -->

# Lip reader (Auto-AVSR)

Web app that reads lips from a short video of one person facing the camera (no audio used, English only).
Built on the pretrained [Auto-AVSR](https://github.com/mpc001/auto_avsr) visual model (Apache-2.0, see `NOTICE`).
Optional "simulate blur" control shows how robust a model is to blurry video.

## Run locally
    python -m pip install -r requirements.txt     # Python 3.10-3.13
    python download_weights.py          # fetches the pretrained model (~1 GB) into models/
    python app.py                       # http://localhost:7860

## Lip tracking
If MediaPipe is installed (`mediapipe==0.10.14`, Python <= 3.11 only) the app tracks lip landmarks. On newer Python it
automatically falls back to OpenCV's face detector and *estimates* the mouth position from the face box - no extra install,
but less precise: use clear, front-facing, well-lit video. Crop size follows the mouth width, so video resolution doesn't matter.

## Weights (the one thing you must sort out)
`models/vsr_trlrs3vox2_base.pth` is the Auto-AVSR pretrained model. `download_weights.py` tries, in order:
1. the file already in `models/`  (**most reliable: copy it in before you build/deploy**)
2. env var `WEIGHTS_URL` (any direct link, e.g. the file in a Hugging Face model repo)
3. Google Drive via gdown (Auto-AVSR's own link; Drive may refuse with a download-quota error)

Your own fine-tuned weights: save them as `models/finetuned.pth` / `models/blur_aware.pth` (or set `FINETUNED_URL` /
`BLUR_AWARE_URL`). They then appear in the app's Model dropdown automatically.
If no weights are found the app still starts and tells the user the weights are missing.

## Deploy - cheapest options first
Cost reality (as of Hugging Face's docs when I checked): **Gradio and Docker Spaces need a paid plan (PRO) to create**, except
that a free personal account may host up to 2 Gradio Spaces on ZeroGPU. So:

1. **Free, works today, temporary: run it on Colab/Kaggle (free GPU) with a public link.** In one cell:

       !unzip -q lipreader_app.zip && cd lipreader_app && pip install -q -r requirements.txt
       # put the weights in lipreader_app/models/ first (see "Weights"), then:
       !cd lipreader_app && SHARE=1 python app.py      # prints a https://....gradio.live link, valid while the cell runs (<= 1 week)

   Same trick works on your own laptop (`SHARE=1 python app.py`) - the link goes to your machine while it is on.
2. **Free, permanent, untested by me: Hugging Face ZeroGPU Space** (Gradio SDK, free accounts get up to 2). `app.py` already uses
   `@spaces.GPU` when available. Create a Gradio Space, upload this folder, add the weights (git-lfs) or a `WEIGHTS_URL` secret.
   ZeroGPU has its own limits (quota, supported torch versions) that I have not tested - check the Space build log.
3. **Paid / own server:** Docker works anywhere:

       docker build -t lipreader .
       docker run -p 7860:7860 lipreader          # add -e WEIGHTS_URL=... if weights are not baked in
       # GPU host: remove the CPU-torch line in Dockerfile and run with --gpus all

## Settings (env vars)
`MAX_SECONDS` (default 12) longest video accepted, `BEAM` beam width (default 10 on GPU, 5 on CPU; lower = faster),
`PORT` (default 7860), `SHARE=1` (temporary public gradio.live link).

## Know before you deploy
- **Speed:** on a 2-vCPU CPU machine a 3-second clip took about 6-12 s in my test (random weights, so real timing will
  differ). A GPU is much faster. Weights load on first use, so the first request is slow.
- **Memory:** the model is ~250M parameters; allow ~4 GB RAM.
- **Accuracy:** lip reading is hard. Auto-AVSR reports 24.6% word error rate on LRS3 with clean, front-facing speakers;
  expect much worse on blurry, side-on, dark or non-English video. Show results as a best guess, not as fact.
- **Privacy:** uploaded videos show people's faces and are processed on the server. Tell users, don't store videos,
  and get consent for any video that isn't the user's own.
- The model was not trained on your data. Fine-tuning (separate training project) can improve it on a specific domain.
