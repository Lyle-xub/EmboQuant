"""Install CogACT's prompt-token cache into an isolated Fragment benchmark."""

from pathlib import Path
import shutil


def install_prompt_cache(source):
    module = "cogact_prompt_tokens.py"
    shutil.copyfile(Path(__file__).with_name(module), source / module)
    runner = source / "cogact_sbq.py"
    text = runner.read_text(encoding="utf-8")
    anchor = 'if __name__ == "__main__":'
    if text.count(anchor) != 1:
        raise ValueError("The staged CogACT runner's entry point changed")
    hook = "from cogact_prompt_tokens import install_prompt_tokens\ninstall_prompt_tokens(PairedCogACTPipeline)\n\n\n"
    text = text.replace(anchor, hook + anchor)
    compile(text, str(runner), "exec")
    runner.write_text(text, encoding="utf-8")
