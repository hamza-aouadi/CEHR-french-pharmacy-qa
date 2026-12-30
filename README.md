## Google Colab

Upload CEHR_End_to_End.zip to /content using the Files pane. Leave the file zipped. Run one cell. Pick archive for existing reports or full for new experiments.

```python
from google.colab import drive
drive.mount('/content/drive')
!python -u /content/CEHR_End_to_End.zip archive
```

To run new inference, select a GPU runtime, upload the ZIP again if the runtime changed, then use this cell.

```python
from google.colab import drive
drive.mount('/content/drive')
!python -u /content/CEHR_End_to_End.zip full
```

The same command resumes after a disconnect. Reconnect Drive and upload the identical ZIP if /content was reset. Only run one writer at a time. Output is under MyDrive/FQA_research/CEHR_package. Keep this directory private because the new run stores question text, answers, passages and model outputs. Check storage before a long run. Model downloads and Wikipedia shards use temporary runtime storage. Repeated Colab sessions may be necessary. No training or proprietary API key is required. Access to public Hugging Face repositories and a compatible PyTorch CUDA runtime is required for live runs.

| Mode | Input and output |
|---|---|
| archive | CPU. Reads bundled V3 numeric records, recalculates comparisons, creates V3_ARCHIVE_ONLY. No inference. |
| prepare | CPU. Downloads and verifies the pinned OEQ export. Creates source_records.json, source.json and proposed_split.csv under study_*. |
| smoke | CPU. Synthetic model outputs and data for a software test. Never cite these scores. |
| pilot | GPU. Runs the same stages on development cases only and 2,000 passages. Its internal test labels denote pilot evaluation only. See results/split.csv. |
| full | GPU. Fresh study with 154 development and 1,390 test questions. Default cap 60,000 eligible passages. |

For a local run use Python 3.11 or 3.12, install the appropriate CUDA build of PyTorch first, then python -m pip install -r requirements.txt and python run.py full --no-install --root ./outputs. Colab installs the other dependencies automatically. Use --source /path/to/oeq.jsonl only with the exact original source bytes. A different --cap creates a separate run. The code rejects cap values below 100. No run automatically falls back to synthetic scores.


