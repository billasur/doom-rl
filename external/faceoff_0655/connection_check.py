from dotenv import load_dotenv
from daytona import Daytona
load_dotenv(".env")
b=next(b for b in Daytona().v0.list() if b.name=="doom-rl-coordinator")
print("block_all",b.network_block_all,"CIDR allowlist configured",bool(getattr(b,"network_allow_list",None)),"domain allowlist",getattr(b,"domain_allow_list",None),flush=True)
for cmd in ["python -c 'import os; import modal; from modal.config import config; from urllib.parse import urlsplit; print(modal.__version__, [(urlsplit(x).hostname,urlsplit(x).port) for x in config.get(\"server_url\").split(\",\")]);print({k:(k in os.environ) for k in (\"HTTPS_PROXY\",\"HTTP_PROXY\",\"NO_PROXY\",\"MODAL_TOKEN_ID\",\"MODAL_TOKEN_SECRET\")})'",
            "timeout 6 curl -sS -I https://api.modal.com 2>&1 | head -6",
            "timeout 6 curl -sS -I https://api.modal2.com 2>&1 | head -6"]:
    result=b.process.exec(cmd,timeout=12)
    print(result.exit_code,result.result.strip(),flush=True)
