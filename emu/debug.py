import os, sys, time, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import numpy as np
from run_emu import build, igp_routes, NS, h
from src.topology import Network, NODES
from src import config as C
net = Network(); X = NS(); ifc = build(net, X)
for a, cmds in igp_routes(net, ifc, set()).items(): X.run(f"r{a}", "; ".join(cmds), True)
ing = NODES.index("STTL")
print(net.paths["A"][0], net.path_site["A"][0])
for cmd in ["ip -6 route show", "ip -6 route get fc01:1:1::1", "sysctl net.ipv6.conf.all.seg6_enabled net.ipv6.conf.all.forwarding"]:
    print("== r0", cmd); print(X.run(f"r{ing}", cmd).stdout[:1500], X.run(f"r{ing}", cmd).stderr[:300])
site = NODES.index(net.path_site["A"][0]); si = C.SITES.index(net.path_site["A"][0])
print("== site routes"); print(X.run(f"r{site}", "ip -6 route show; ip -6 route show table local | head -5").stdout[:2000])
# listener in NF ns, send one packet
l = subprocess.Popen(["ip", "netns", "exec", f"n{si}", sys.executable, "-c",
    "import socket;s=socket.socket(socket.AF_INET6,socket.SOCK_DGRAM);s.bind(('::',5000));s.settimeout(3);\ntry:\n print('NF got',s.recvfrom(2000)[1])\nexcept Exception as e: print('NF none',e)"])
time.sleep(0.5)
print(X.run(f"r{ing}", f"{sys.executable} -c \"import socket;s=socket.socket(socket.AF_INET6,socket.SOCK_DGRAM);print(s.sendto(b'x'*100,('fc01:1:1::1',5000)))\"").stdout)
l.wait()
for r in range(len(NODES)):
    o = X.run(f"r{r}", "nstat -az 2>/dev/null | grep -E 'Ip6InNoRoutes|Ip6OutNoRoutes|Ip6InDiscards|Ip6InHdrErrors|Ip6InAddrErrors|Ip6ForwDatagrams' | awk '$2>0'").stdout
    if o.strip(): print("r", r, NODES[r], o.replace("\n", " | "))
