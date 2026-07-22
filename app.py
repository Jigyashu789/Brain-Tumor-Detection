import os
import sys

# Ensure root project path is in sys.path for IDE import resolution
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from app_pages.multipage import StreamlitAppManager  # type: ignore # pyrefly: ignore [missing-import]
from app_pages.page_summary import page_summary_body  # type: ignore # pyrefly: ignore [missing-import]
from app_pages.page_mri_visualizer import page_mri_visualizer_body  # type: ignore # pyrefly: ignore [missing-import]
from app_pages.page_ml_performance import page_ml_performance_metrics  # type: ignore # pyrefly: ignore [missing-import]
from app_pages.page_tumor_detector import page_tumor_detector_body  # type: ignore # pyrefly: ignore [missing-import]
from app_pages.page_project_hypothesis import page_project_hypothesis_body  # type: ignore # pyrefly: ignore [missing-import]

# Initialize multi-page application manager
app = StreamlitAppManager(app_title='Brain Tumor MRI Diagnostic Center', app_icon='🧠')

# Register application pages
app.register_page('Overview & Summary', page_summary_body)
app.register_page('MRI Feature Visualizer', page_mri_visualizer_body)
app.register_page('Model Diagnostics & Performance', page_ml_performance_metrics)
app.register_page('Interactive Tumor Detection', page_tumor_detector_body)
app.register_page('Hypothesis & Evaluation', page_project_hypothesis_body)

if __name__ == '__main__':
    app.run()

