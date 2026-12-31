from pathlib import Path
from dotenv import load_dotenv
import runpy

project_dir = Path(__file__).parent
load_dotenv(project_dir / ".env")

runpy.run_path(str(project_dir / "main.py"), run_name="__main__")