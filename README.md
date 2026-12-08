# Cropped road sign recognition and image robustness audit
Benchmark the recognition stage of a roadway image review tool using the real [German Traffic Sign Recognition Benchmark](https://benchmark.ini.rub.de/), distributed via its archival image files. Sample every fourth numbered frame within each official training track, retain all official labelled test images, and evaluate 43 classes using accuracy, macro F1 and per-class recall. Compare a majority baseline with HOG/linear SVM; audit intensity attenuation and a central mask on the **same real test images**. Those distortions are controlled stress tests, not field lighting or occlusion measurements.

The interface classifies an **already cropped** sign: no detection, localization, video tracking, or emergency use. German benchmark geography and imagery are not transferable by default. Monitor per-category misses and unseen sign types on separate, human-reviewed local data; never use this to make live driving decisions. Dataset files are fetched, not redistributed.

### Run locally (Python 3.12)

```sh
python -m pip install -r requirements.txt
python run.py train
python run.py predict
python run.py serve --port 8000
```

The report is `outputs/report.html`; its JSON includes source URLs, file sizes and SHA-256 hashes. Training downloads source data into an untracked cache. `GET /health` checks whether a local model artifact exists. `POST /predict` takes JSON `{"input":"your query"}`; for image projects use `"base64:"` followed by base64-encoded PNG/JPEG bytes, or pass a local image path to the CLI only. The local service is an educational demo, not an authenticated production endpoint.

After training, run `python smoke.py` for a local HTTP/CLI integration check. For vision projects training writes a local benchmark image to `example.png` only for the smoke test, excluded from version control.
