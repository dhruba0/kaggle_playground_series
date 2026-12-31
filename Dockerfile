FROM python:3.11-slim
workdir /app/
run pip install --no-cache-dir -r requirements.txt
copy *.py config.yaml .
CMD ["python", "run_pipeline.py"]
