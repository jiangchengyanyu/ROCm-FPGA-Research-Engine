FROM rocm/pytorch:latest

WORKDIR /workspace/fpga-knowledge-agent

COPY requirements.txt .
RUN python -m pip install --upgrade pip && \
    python -m pip install -r requirements.txt

COPY . .

EXPOSE 7860

CMD ["python", "src/ui/app.py"]
