import base64
from datetime import datetime
import joblib


def generate_csv_download_link(dataframe):
    """
    Generates a base64 encoded HTML download link for a pandas DataFrame.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_bytes = dataframe.to_csv(index=False).encode()
    b64_encoded = base64.b64encode(csv_bytes).decode()
    
    download_link = (
        f'<a href="data:file/csv;base64,{b64_encoded}" '
        f'download="Diagnostic_Report_{timestamp}.csv" '
        f'style="display: inline-block; padding: 8px 16px; background-color: #2e7d32; color: white; '
        f'text-decoration: none; border-radius: 4px; font-weight: bold;" target="_blank">'
        f'📥 Download Diagnostic Report (CSV)</a>'
    )
    return download_link


def read_serialized_object(file_path):
    """
    Loads and returns a serialized object using joblib.
    """
    return joblib.load(filename=file_path)


# Backward compatibility alias
load_pkl_file = read_serialized_object
download_dataframe_as_csv = generate_csv_download_link

