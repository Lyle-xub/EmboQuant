"""Install CogACT's prompt-token cache into an isolated Fragment benchmark."""

from pathlib import Path
import shutil


def install_prompt_cache(source):
    module = "cogact_prompt_tokens.py"
    shutil.copyfile(Path(__file__).with_name(module), source / module)
