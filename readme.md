# Smart Farm Advisor

This project is a Streamlit web application that provides intelligent crop and fertilizer recommendations using machine learning and Google's Gemini AI.

## Features

- **Crop Recommendation**: Suggests the best crops to plant based on soil nutrients and environmental conditions.
- **Fertilizer Recommendation**: Recommends suitable fertilizers for the predicted crop.
- **AI-Powered Insights**: Integrates with Google's Gemini AI to provide detailed farming advice, economic analysis, and best practices.
- **Interactive UI**: A user-friendly web interface built with Streamlit to input farm data and view recommendations.

## Setup and Installation

1.  **Clone the repository:**
    ```bash
    git clone <your-repository-url>
    cd <repository-folder>
    ```

2.  **Create a virtual environment and activate it:**
    ```bash
    # Windows
    python -m venv venv
    .\venv\Scripts\activate
    ```

3.  **Install the required packages:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Set up your environment variables:**
    Create a file named `.env` in the root of the project and add your Google Gemini API key:
    ```
    GEMINI_API_KEY="YOUR_API_KEY_HERE"
    ```

## Usage

1.  **Train the Models (First-time setup):**
    The application requires pre-trained models. To generate them, open `app.py`, uncomment the `main()` call at the bottom of the file, and run it once:
    ```python
    # In app.py, around line 644
    if __name__ == "__main__":
        # ...
        main() # Make sure this line is not commented out
        # ...
    ```
    Run the script:
    ```bash
    python app.py
    ```
    After the models are saved, you can comment out the `main()` call again.

2.  **Run the Streamlit Application:**
    Execute the following command in your terminal:
    ```bash
    streamlit run app.py
    ```
    Open your web browser and navigate to the local URL provided by Streamlit.
