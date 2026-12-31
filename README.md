

\# Offline Color Assistant



\## Overview



Offline Color Assistant is a Python-based computer vision application that identifies prominent colours in captured images and generates simple, speech-friendly text responses.



The system is designed for assistive applications where internet connectivity and computational resources may be limited. All image processing and inference are performed locally without using cloud APIs.



\## Features



\- Fully offline image processing after initial setup

\- Local object detection using YOLOv8 Nano

\- Adaptive K-means colour extraction

\- HSV-based colour naming

\- Saliency-based foreground identification

\- Uniform background removal

\- Object relevance scoring

\- Monochrome image handling

\- Low-light detection

\- Single-image and batch processing

\- CSV output generation

\- CPU and memory performance benchmarking



\## Technology Stack



\- Python 3.12

\- OpenCV Contrib

\- NumPy

\- Ultralytics YOLOv8

\- PyTorch

\- Psutil



\## Project Structure



```text

OfflineColorAssistant/

├── documentation/

├── experiments/

├── models/

│   └── yolov8n.pt

├── results/

│   ├── final\_result.csv

│   ├── test\_evaluation.csv

│   ├── benchmark\_results.csv

│   └── fresh\_environment\_results.csv

├── src/

│   ├── \_\_init\_\_.py

│   ├── color\_extractor.py

│   ├── color\_mapper.py

│   ├── image\_processor.py

│   ├── object\_detector.py

│   ├── relevance.py

│   └── saliency\_detector.py

├── test\_images/

├── benchmark.py

├── download\_model.py

├── main.py

├── requirements.txt

├── .gitignore

└── README.md

```



\## Installation



Python 3.12 is recommended.



Open a terminal inside the project directory.



\### 1. Create a virtual environment



```cmd

python -m venv venv

```



\### 2. Activate the virtual environment (Windows)



```cmd

venv\\Scripts\\activate

```



\### 3. Install dependencies



```cmd

python -m pip install -r requirements.txt

```



\### 4. Resolve OpenCV package conflicts



The application requires OpenCV Contrib for saliency detection. Multiple OpenCV distributions may cause conflicts.



```cmd

python -m pip uninstall opencv-python opencv-python-headless opencv-contrib-python-headless -y

```



```cmd

python -m pip install --force-reinstall --no-deps opencv-contrib-python==5.1.0.95

```



\### 5. Verify installation



```cmd

python -c "import cv2, torch, ultralytics, numpy, psutil; print('Imports successful'); print('Saliency available:', hasattr(cv2, 'saliency'))"

```



Expected output:



```text

Imports successful

Saliency available: True

```



\### 6. Verify the local model



Ensure that the following model file is available:



```text

models/yolov8n.pt

```



The model is included in the submission package.



Internet connectivity is required for initial dependency installation. Once setup is complete, the application can run offline.



\## Usage



\### Single-image processing



```cmd

python main.py --image test\_images/test8.jpg

```



\### Batch processing



```cmd

python main.py --input test\_images --output results/final\_result.csv

```



To process a different collection of photographs, replace the input directory with the desired folder.



\### Output Format



The generated CSV contains three columns:



| Column | Description |

|---|---|

| image | Input image filename |

| response | Generated colour description |

| time\_taken\_seconds | Image processing time in seconds |



\### Example Response



```text

The prominent regions in the scene contain shades of brown, orange, grey and blue.

```



\## Processing Workflow



1\. Read and validate the input image.

2\. Analyse brightness and saturation.

3\. Handle low-light and monochrome images.

4\. Identify prominent regions using saliency detection.

5\. Detect known objects using the local YOLO model.

6\. Rank detected objects according to relevance.

7\. Extract dominant colours using adaptive K-means clustering.

8\. Convert representative colours into human-readable names using HSV thresholds.

9\. Generate a natural language response.

10\. Record the response and processing time.



If reliable object detection is unavailable, the system falls back to prominent-region or scene-level colour extraction.



\## Testing and Evaluation



The final dataset consists of 13 photographs covering:



\- Natural landscapes

\- Flowers and vegetation

\- Complex indoor environments

\- Everyday objects

\- Multiple coloured objects

\- Detailed foreground subjects

\- Monochrome photographs

\- Background interference



Expected responses were assessed through visual inspection and compared with the generated responses.



Detailed observations are available in:



```text

results/test\_evaluation.csv

```



\## Performance



Final dataset processing results:



| Metric | Result |

|---|---|

| Images processed | 13 |

| Total image processing time | 5.6387 seconds |

| Average processing time | 0.4337 seconds |

| Reported processing failures | 0 |



An earlier benchmark using 12 images recorded:



| Metric | Result |

|---|---|

| Logical CPU cores | 8 |

| Average CPU usage | 20.78% |

| Peak CPU usage | 55.55% |

| Sampled peak RAM usage | 429.10 MB |



Performance may vary depending on hardware, image complexity and system load.



Image processing times exclude initial model loading.



\### Run Performance Benchmark



```cmd

python benchmark.py

```



\## Offline Verification



The application was tested with internet connectivity disabled. Model inference, colour extraction and response generation were performed locally.



Dependency installation and batch execution were also tested in a separate, newly created virtual environment on the development machine.



\## Known Limitations



\- Lighting and shadows may affect colour classification.

\- Background colours may influence foreground colour extraction.

\- Small colour regions may not appear in the final response.

\- Transparent and reflective objects are challenging.

\- Object detection is limited by the pretrained model's supported classes.

\- Similar shades may be grouped under a common colour name.

\- The system does not recover original colours from monochrome images.

\- Colour evaluation is qualitative rather than pixel-level.



\## Future Improvements



\- Lightweight object segmentation

\- Improved foreground and background separation

\- Adaptive colour naming under different lighting conditions

\- Better detection of small colour regions

\- Optimization for embedded and mobile devices

\- Text-to-speech integration



