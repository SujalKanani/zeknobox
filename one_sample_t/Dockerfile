# One-sample t test ZKP (p-value method: Lookup table)
# zkpenv is created inside the image with micromamba, and t_test_one_sample.sh activates
# it exactly as on your server (CONDA_ENV=zkpenv, found at /opt/conda/envs/zkpenv).
# SRS: /opt/conda/srs (next to the env, as on the server); mount your folder there:
#   -v /path/to/micromamba/srs:/opt/conda/srs
#   docker build -t t-test-one-sample .
#   docker run --rm -v "$PWD/datasets:/app/datasets" -v "$PWD/artifacts:/app/artifacts" \
#     -v "$PWD/runs:/app/runs" -v "$PWD/lookup_tables:/app/lookup_tables" \
#     -v "$PWD/private:/app/private" t-test-one-sample data build run
#   (see README, section Docker). Every setting of the bash file can be given with -e VAR=value.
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

# code only; datasets/, artifacts/, runs/, lookup_tables/, private/ are volumes (private/ = your
# secret salt key, never part of the image)
COPY t_test_one_sample.sh run_setup_pro.py \
     circuit_c0.py \
     circuit_c1.py circuit_c2.py make_datasets_t.py README.md ./
COPY tests ./tests
COPY examples ./examples
# the shipped store, used when no datasets volume is mounted
COPY datasets ./datasets

# bash, not the image's own entrypoint: the script activates zkpenv itself
ENTRYPOINT ["bash", "t_test_one_sample.sh"]
CMD ["build", "run", "sign"]
