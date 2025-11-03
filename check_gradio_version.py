import pkg_resources
import sys

try:
    version = pkg_resources.get_distribution("gradio").version
    print(f"Gradio version: {version}")
except Exception as e:
    print(f"Error getting Gradio version: {e}")
    sys.exit(1)