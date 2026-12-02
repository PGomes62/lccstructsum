# Build: podman build --target inference -t strucsum:v1.2 .
# Eval:  podman build --target evaluation -t strucsum-eval:v1.2 .
FROM docker.io/library/python:3.11-slim-bookworm AS inference
WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
COPY requirements.txt constraints-container.txt /app/
RUN python -m pip install --no-cache-dir -r requirements.txt -c constraints-container.txt \
    && python -m pip check
COPY main.py graph_builder.py prompt_builder.py lmstudio_client.py prepare_data.py evaluator.py export_prompts.py /app/
COPY tests/ /app/tests/
ENTRYPOINT ["python", "main.py"]

FROM inference AS evaluation
ENV NLTK_DATA=/opt/nltk_data \
    HF_HOME=/cache/huggingface \
    XDG_CACHE_HOME=/cache
COPY requirements-eval.txt requirements-container-eval.txt /app/
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch==2.7.1+cpu' \
    && python -m pip install --no-cache-dir -r requirements-container-eval.txt -r requirements-eval.txt -c constraints-container.txt \
    && python -m pip check
# SummaCConv procura este checkpoint no diretório de trabalho. Baixá-lo
# no build evita tentar gravar em /app durante a execução rootless.
RUN python -c "import nltk; nltk.download('punkt', download_dir='/opt/nltk_data', raise_on_error=True); nltk.download('punkt_tab', download_dir='/opt/nltk_data', raise_on_error=True); assert nltk.sent_tokenize('One sentence. Another sentence.') == ['One sentence.', 'Another sentence.']" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://raw.githubusercontent.com/tingofurro/summac/master/summac_conv_vitc_sent_perc_e.bin', '/app/summac_conv_vitc_sent_perc_e.bin')" \
    && chmod -R a+rX /opt/nltk_data /app/summac_conv_vitc_sent_perc_e.bin \
    && python -c "from rouge_score import rouge_scorer; from bert_score import score; from summac.model_summac import SummaCConv; SummaCConv(models=['vitc'], bins='percentile', granularity='sentence', nli_labels='e', device='cpu', start_file='default', agg='mean')"
ENTRYPOINT ["python", "evaluator.py"]
