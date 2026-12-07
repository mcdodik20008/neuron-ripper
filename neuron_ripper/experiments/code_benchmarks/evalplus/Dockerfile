FROM python:3.11.14-slim-bookworm@sha256:65a93d69fa75478d554f4ad27c85c1e69fa184956261b4301ebaf6dbb0a3543d

LABEL org.opencontainers.image.revision="26d6d00bb1fd0fa37f39c99d5290da67891d1c5e"
ENV EVALPLUS_OFFICIAL_COMMIT=26d6d00bb1fd0fa37f39c99d5290da67891d1c5e \
    PYTHONPATH=/opt/evalplus \
    PYTHONDONTWRITEBYTECODE=1

COPY requirements.txt /tmp/evalplus-requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/evalplus-requirements.txt

ADD --checksum=sha256:a0bba19b3a3d1054d064939866befbfafe6c1ab43ded24f16ff2e26703aa1d47 https://codeload.github.com/evalplus/evalplus/tar.gz/26d6d00bb1fd0fa37f39c99d5290da67891d1c5e /tmp/evalplus.tar.gz
RUN mkdir -p /opt/evalplus && \
    tar -xzf /tmp/evalplus.tar.gz -C /opt/evalplus --strip-components=1 "evalplus-${EVALPLUS_OFFICIAL_COMMIT}/evalplus" && \
    rm /tmp/evalplus.tar.gz && \
    python -c "from evalplus.evaluate import evaluate; from evalplus.sanitize import sanitize; from tree_sitter import Language, Parser; import tree_sitter_python; Parser(Language(tree_sitter_python.language()))"

USER 65534:65534
WORKDIR /tmp
