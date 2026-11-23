# Keep interactive and noninteractive SSH commands in the installed environment.
case "$PATH" in
    /opt/venv/bin:*) ;;
    *) export PATH="/opt/venv/bin:$PATH" ;;
esac
eval "$(/opt/venv/bin/python -m decentralized_llm.launch.bootstrap shell)"
