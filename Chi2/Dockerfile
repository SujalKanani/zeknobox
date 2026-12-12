# One-sample chi-square variance test ZKP (p-value method: Lookup table)
# zkpenv is created inside the image with micromamba, and chi2_variance.sh activates
# it exactly as on your server (CONDA_ENV=zkpenv, found at /opt/conda/envs/zkpenv).
# SRS: /opt/conda/srs (next to the env, as on the server); mount your folder there:
#   -v /path/to/micromamba/srs:/opt/conda/srs
#   docker build -t chi2-variance .
#   docker run --rm -v "$PWD/datasets:/app/datasets" -v "$PWD/artifacts:/app/artifacts" \
#     -v "$PWD/runs:/app/runs" -v "$PWD/lookup_tables:/app/lookup_tables" \
#     -v "$PWD/private:/app/private" chi2-variance data build run
#   (see README, section Docker). Every setting of the bash file can be given with -e VAR=value.
#   private/ (your secret salt key) is a volume and never part of the image.
FROM mambaorg/micromamba:1.5.10

USER root
ENV MAMBA_ROOT_PREFIX=/opt/conda MICROMAMBA=/usr/bin/micromamba CONDA_ENV=zkpenv \
    USE_TMUX=no PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY requirements.txt .
RUN micromamba create -y -n zkpenv -c conda-forge python=3.10 pip \
 && micromamba run -n zkpenv pip install \
      --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt \
 && micromamba clean -a -y

# code only; datasets/, artifacts/, runs/, lookup_tables/, private/ are volumes
COPY chi2_variance.sh run_setup_pro.py \
     circuit_c0.py \
     circuit_c1.py circuit_c2.py make_datasets_chi2.py README.md ./
COPY tests ./tests
COPY examples ./examples
# the shipped store, used when no datasets volume is mounted
COPY datasets ./datasets

# bash, not the image's own entrypoint: the script activates zkpenv itself
ENTRYPOINT ["bash", "chi2_variance.sh"]
CMD ["build", "run", "sign"]
