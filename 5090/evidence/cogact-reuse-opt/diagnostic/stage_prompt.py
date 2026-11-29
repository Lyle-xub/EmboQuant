"""Stage the opt-in exact CogACT prompt-token candidate and paired benchmark."""

import importlib.util
from pathlib import Path
import shutil


def prepare(*, campaign, model, run, source, launcher, env):
    env["QMQ_COGACT_DIAG_CLOCK"] = "0"
    env["QMQ_COGACT_PROMPT_TOKENS"] = "0"
    env["QMQ_COGACT_DIAG_TOGGLE_ATTR"] = "qmq_prompt_tokens_enabled"
    own_dir = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("qmq_cogact_diag", own_dir / "stage.py")
    diag = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(diag)
    diag.prepare(campaign=campaign, model=model, run=run, source=source, launcher=launcher, env=env)
    shutil.copyfile(own_dir.parents[2] / "fragment/cogact_prompt_tokens.py", source / "cogact_prompt_tokens.py")
    runtime = source / "cogact_sbq.py"
    text = diag.replace(runtime.read_text(encoding="utf-8"), 'if __name__ == "__main__":',
        'from cogact_prompt_tokens import install_prompt_tokens\n'
        'install_prompt_tokens(PairedCogACTPipeline)\n\n\n'
        'if __name__ == "__main__":')
    compile(text, str(runtime), "exec")
    runtime.write_text(text, encoding="utf-8")
