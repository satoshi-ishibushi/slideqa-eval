FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && pip check
COPY src src
COPY config config
COPY scripts scripts
COPY tests tests
ENV HF_HUB_OFFLINE=1 HF_HOME=/tmp/hf PYTHONDONTWRITEBYTECODE=1
RUN python -c 'from transformers import Qwen3_5ForConditionalGeneration, Gemma4ForConditionalGeneration' && python -m unittest discover -s tests
CMD ["bash"]
