# ShelfSense AI – Smart Retail Inventory Management

## Project Overview

ShelfSense AI is an AI-powered retail inventory management solution designed to automate shelf monitoring, product detection, stock availability estimation, and replenishment recommendations.

The system uses computer vision and machine learning to analyze shelf images, short videos, and live camera feeds, helping retailers reduce stockouts, manual inventory inspections, and shelf replenishment inefficiencies.

## Key Features

- Automatic product detection using YOLOv8.
- Shelf image and video analysis.
- Real-time camera-based product detection.
- Automatic empty-space identification.
- Estimated shelf capacity and availability.
- Automatic product shortage estimation.
- Intelligent replenishment recommendations.
- Colour-coded stock alerts:
  - Red – Low stock.
  - Yellow – Medium stock.
  - Green – Good stock.
- Inventory and warehouse stock management.
- 30-day demand forecasting using Random Forest.
- Interactive and responsive demand forecasting charts.
- Scan history management.
- PDF and Excel inventory reports.
- Business impact analysis.

## Supported Product Brands

- Coca-Cola
- Pepsi
- Fanta
- Sprite

## Technologies Used

| Component | Technology |
|---|---|
| Programming Language | Python |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |
| Object Detection | YOLOv8, Ultralytics |
| Computer Vision | OpenCV |
| Deep Learning | PyTorch |
| Machine Learning | Random Forest Regressor |
| Database | SQLite |
| Data Processing | Pandas, NumPy |
| Data Visualization | Chart.js |
| Report Generation | ReportLab, OpenPyXL |

## System Requirements

- Windows, Linux or macOS.
- Python 3.11 recommended.
- Minimum 8 GB RAM.
- 16 GB RAM recommended.
- NVIDIA GPU optional for faster detection.
- Webcam optional for live detection.
- Internet connection for installing dependencies and loading Chart.js.

The application can run on a CPU without a dedicated GPU, although detection may be slower.

## Project Structure

```text
ShelfSense-AI/
│
├── app.py
├── auto_shelf.py
├── requirements.txt
├── inventory.db
├── sample_sales.csv
├── README.md
│
├── models/
│   ├── product_best.pt
│   └── shelf_best.pt
│
├── templates/
│   └── index.html
│
└── static/
    ├── css/
    │   └── style.css
    └── js/
        └── app.js
```

## Installation and Setup

### Step 1: Extract the Project

Download and extract the project ZIP file into a preferred location.

Open the extracted project folder in Visual Studio Code or any preferred code editor.

Open a terminal inside the project directory.

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 3: Activate the Virtual Environment

For Windows:

```cmd
venv\Scripts\activate
```

For Linux or macOS:

```bash
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If the requirements.txt file is unavailable, install the required libraries using:

```bash
pip install flask ultralytics opencv-python numpy pandas pillow scikit-learn reportlab openpyxl
```

### Step 5: Verify Trained Models

Ensure the following pretrained custom model files are available inside the models directory:

```text
models/product_best.pt
models/shelf_best.pt
```

- product_best.pt – Detects and classifies the four beverage brands.
- shelf_best.pt – Detects empty spaces and occupied shelf positions.

The models are already trained. Additional model training is not required to run the demonstration.

### Step 6: Run the Application

```bash
python app.py
```

### Step 7: Open the Application

Open the following URL in a web browser:

```text
http://127.0.0.1:5005
```

If a different port is configured, use the URL displayed in the terminal.

## Solution Demonstration

### 1. AI Shelf Scanner

1. Navigate to AI Shelf Scanner.
2. Upload a retail shelf image or short video.
3. Click Run AI Analysis.
4. The system automatically analyzes the uploaded media.
5. View the detected products, estimated empty spaces, shelf availability, shortages, and replenishment recommendations.

No manual planogram configuration is required for automatic shelf analysis.

### 2. Automatic Stock Alerts

After completing a scan, the system displays a stock notification based on estimated shelf availability and shortage.

| Status | Condition |
|---|---|
| Low Stock | Shortage exceeds 20 units or availability is 50% or below |
| Medium Stock | Availability is above 50% and below 80%, unless the low-stock rule applies |
| Good Stock | Availability is 80% or above, unless the low-stock rule applies |
| Fully Stocked | No estimated shortage and full availability |

### 3. Inventory Management

The Inventory & Settings module allows store managers to configure product capacity, warehouse stock, selling price, and stock thresholds.

Example configuration:

| Product | Capacity | Warehouse | Threshold | Price |
|---|---:|---:|---:|---:|
| Coca-Cola | 26 | 50 | 40 | 40 |
| Pepsi | 26 | 50 | 40 | 40 |
| Fanta | 26 | 50 | 40 | 40 |
| Sprite | 26 | 50 | 40 | 40 |

These values are optional sample settings for demonstrating warehouse-based inventory management.

### 4. Demand Forecasting

1. Navigate to Demand Forecast.
2. Upload the provided sample_sales.csv file.
3. Click Import & Forecast.
4. View the predicted sales demand for the next 30 days.
5. Hover over the interactive charts to view the date and predicted sales quantity.

The system uses a Random Forest Regressor to predict future product demand using historical sales records.

The CSV file must follow this format:

```csv
name,day,units
Coca-Cola,2026-11-01,120
Pepsi,2026-11-01,150
Fanta,2026-11-01,140
Sprite,2026-11-01,75
```

A minimum of 21 consecutive daily sales records per brand is required. A dataset containing 90 days of synthetic sales records is recommended for demonstration.

### 5. Scan History

The Scan History module stores previous scan records in the SQLite database for future reference and inventory monitoring.

### 6. Report Generation

Navigate to Inventory & Settings to download inventory reports in PDF or Excel format.

### 7. Business Impact Analysis

The Business Impact module estimates potential operational and financial benefits, including:

- Reduction in manual inspection time.
- Monthly labour time savings.
- Potential labour cost equivalent.
- Potential recovered sales through reduced stockouts.

The results are scenario-based estimates calculated using the provided business assumptions.

## Model Performance

### Product Detection Model

| Evaluation Metric | Result |
|---|---:|
| Precision | 84.36% |
| Recall | 69.91% |
| F1 Score | 76.45% |
| mAP@50 | 77.71% |
| mAP@50–95 | 59.29% |

### Shelf Detection Model

| Evaluation Metric | Result |
|---|---:|
| Precision | 54.99% |
| Recall | 63.15% |
| F1 Score | 58.79% |
| mAP@50 | 47.81% |
| mAP@50–95 | 24.08% |

These metrics represent performance on the respective evaluation datasets and do not guarantee identical performance on unseen retail shelf images.

## Business Benefits

- Reduced manual inventory inspection.
- Faster identification of stock shortages.
- Improved shelf replenishment efficiency.
- Better product availability.
- Data-driven inventory planning.
- Reduced potential revenue loss due to stockouts.
- Improved retail operational efficiency.

## Troubleshooting

### Python Module Not Found

Activate the virtual environment and reinstall the dependencies.

```bash
pip install -r requirements.txt
```

### Model File Not Found

Verify that both trained .pt files are present inside the models directory.

### Port Already in Use

Stop any previously running Flask applications or change the port in app.py.

### Charts Not Displaying

Ensure an active internet connection is available for loading Chart.js.

Refresh the browser using Ctrl + F5.

### GPU Not Available

The application should use CPU inference when a compatible CUDA-enabled GPU is unavailable. CPU inference may take longer.

## Limitations

- Detection accuracy depends on image quality, lighting, camera angle, and trained model performance.
- Shelf capacity and missing quantities are estimates based on visible shelf positions.
- Completely empty shelves may not provide enough information to identify the missing product brand.
- Hidden products behind visible bottles cannot be counted reliably.
- Video analysis uses sampled frames rather than cumulative product tracking.
- Demand forecasting results depend on the quality and quantity of historical sales data.
- Sample sales data is synthetic and intended for demonstration.
- The application is a functional prototype intended for demonstration and further development.

## Developer

**Anush Kumar**

Master of Computer Applications (MCA)

Project: ShelfSense AI – Smart Retail Inventory Management Solution