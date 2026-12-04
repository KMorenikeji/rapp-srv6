"""Send one probe packet over every (tenant, list): ingress -> site NF host, NF host -> egress."""
import os, sys, time, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from run_emu import build, igp_routes, NS
from src.topology import Network, NODES
from src import config as C
net = Network(); X = NS(); ifc = build(net, X)
for a, cmds in igp_routes(net, ifc, set()).items(): X.run(f"r{a}", "; ".join(cmds), True)
time.sleep(2)
py = sys.executable
RX = "import socket,sys;s=socket.socket(socket.AF_INET6,socket.SOCK_DGRAM);s.bind(('::',int(sys.argv[1])));s.settimeout(1.5)\ntry:\n s.recvfrom(4000);print('OK')\nexcept Exception:print('LOST')"
TX = "import socket,sys;s=socket.socket(socket.AF_INET6,socket.SOCK_DGRAM);s.sendto(b'\\x00'*1100,(sys.argv[1],int(sys.argv[2])))"
for i, t in enumerate(C.TENANTS):
    for k, p in enumerate(net.paths[t]):
        si = C.SITES.index(net.path_site[t][k]); ing = NODES.index(p[0]); eg = NODES.index(C.TENANT_EGRESS[t])
        r = subprocess.Popen(["ip", "netns", "exec", f"n{si}", py, "-c", RX, "5000"], stdout=subprocess.PIPE, text=True)
        time.sleep(0.3)
        X.run(f"r{ing}", f"{py} -c \"{TX}\" fc01:{i+1:x}:{k+1:x}::1 5000")
        a = r.communicate()[0].strip()
        r = subprocess.Popen(["ip", "netns", "exec", f"r{eg}", py, "-c", RX, "7000"], stdout=subprocess.PIPE, text=True)
        time.sleep(0.3)
        X.run(f"n{si}", f"{py} -c \"{TX}\" fc02:{i+1:x}:{k+1:x}::1 7000")
        b = r.communicate()[0].strip()
        print(t, k, "-".join(p), "site", net.path_site[t][k], "pre", a, "post", b, flush=True)
