# Bioprocess Design Modeling Dashboard

This Streamlit application provides an interactive dashboard for bioprocess design modeling. It allows users to explore and compare batch and continuous bioprocesses using black box models.

## Features

- Interactive parameter adjustment for batch and continuous bioprocesses
- Real-time calculation of space-time yield factors and bioreactor purchase cost factors
- Visualization of results with comparative charts

## Requirements

- **Python 3.11–3.13**. The package versions pinned in `requirements.txt` are compatible with these Python versions. If you don't have one of these versions, download it from [python.org](https://www.python.org/downloads/).

## Installation

1. Clone this repository:
   ```
   git clone https://github.com/LilyWesterhoff/Cultured-Meat-Continuous-vs-Batch.git
   cd Cultured-Meat-Continuous-vs-Batch
   ```

2. Create a virtual environment and install dependencies:
   
    **macOS / Linux**
   ```
   python3.13 -m venv venv  # Use Python 3.11-3.13
   source venv/bin/activate
   pip install -r requirements.txt
   ```

   **Windows** 
   ```
   py -3.13 -m venv venv  # Use Python 3.11-3.13
   venv\Scripts\activate
   pip install -r requirements.txt
   ```

## Running the App

Start the Streamlit app:
```
streamlit run app.py
```

The app will be available at http://localhost:8501

## License

[MIT License](LICENSE)
