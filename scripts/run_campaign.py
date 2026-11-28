"""Campagne d'ablation 2^3 (8 configurations) x niveaux de bruit x graines, reprise automatique.

Chaque run est enregistré dans son propre dossier (voir cyberdef/campaign.py) ; un run déjà terminé
est sauté. On peut donc interrompre et relancer la MÊME commande autant de fois que nécessaire.

Exemples :
  python scripts/run_campaign.py --dry-run                       # liste ce qui reste à faire
  python scripts/run_campaign.py --noise medium --workers 2      # 40 runs (8 configs x 5 graines)
  python scripts/run_campaign.py --noise low high --workers 2    # le reste (session Kaggle suivante)
  python scripts/run_campaign.py --configs D0U0P0 D1U1P1 --seeds 0     # un sous-ensemble
  python scripts/run_campaign.py --smoke                         # test rapide, dossier séparé
  python scripts/run_campaign.py --collect                       # fusionne en 2 CSV plats

Le protocole est lu dans configs/protocol.json (figé). Les chiffres de --smoke ne sont PAS des
résultats : ils vont dans results/smoke/ et ne doivent jamais être mélangés à results/campaign/.
"""
import argparse
import copy
import multiprocessing as mp
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cyberdef.campaign import (ALL_CODES, build_jobs, collect, is_done, load_protocol, protocol_hash,  # noqa: E402
                               run_one)


def _worker(args):
    noise, code, seed, proto, out_root, log_every = args
    return run_one(noise, code, seed, proto, out_root, log_every)


def smoke_protocol(proto: dict) -> dict:
    """Protocole réduit pour vérifier que tout tourne (≈ 1 min). Jamais utilisé pour conclure."""
    p = copy.deepcopy(proto)
    p["dqn"].update(n_episodes=60, eps_decay_steps=1500, learning_starts=200, per_beta_steps=2800)
    p["evaluation"]["n_episodes"] = 5
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", default=os.path.join(ROOT, "configs", "protocol.json"))
    ap.add_argument("--out", default=None, help="dossier de sortie (défaut : results/campaign, ou results/smoke)")
    ap.add_argument("--noise", nargs="+", default=None, help="sous-ensemble de niveaux (low medium high)")
    ap.add_argument("--configs", nargs="+", default=None, help="codes Double/Dueling/PER, ex. D0U0P0 D1U1P1")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1, help="processus en parallèle (1 coeur chacun)")
    ap.add_argument("--log-every", type=int, default=0, help="affiche la progression d'un run tous les N épisodes")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--collect", action="store_true", help="fusionne les runs terminés en 2 CSV plats")
    args = ap.parse_args()

    proto = load_protocol(args.protocol)
    if args.smoke:
        proto = smoke_protocol(proto)
    out_root = args.out or os.path.join(ROOT, "results", "smoke" if args.smoke else "campaign")
    h = protocol_hash(proto)

    if args.collect:
        res_dir = os.path.dirname(out_root.rstrip("/\\"))
        tag = "smoke" if args.smoke else "campaign"
        info = collect(out_root, os.path.join(res_dir, f"{tag}_training_curves.csv"),
                       os.path.join(res_dir, f"{tag}_eval.csv"))
        print(f"Fusion : {info} -> {res_dir}/{tag}_training_curves.csv, {tag}_eval.csv")
        return

    for c in args.configs or []:
        if c not in ALL_CODES:
            ap.error(f"configuration inconnue : {c} (attendu : {ALL_CODES})")
    jobs = build_jobs(proto, args.noise, args.configs, args.seeds)
    todo = [j for j in jobs if not is_done(out_root, j[0], j[1], j[2], h)]
    print(f"Protocole {h} | sortie : {out_root}")
    print(f"{len(jobs)} runs demandés, {len(jobs) - len(todo)} déjà terminés, {len(todo)} à faire")
    if args.dry_run:
        for j in todo:
            print("  à faire :", *j)
        return
    if not todo:
        return

    t0, n_done = time.time(), 0
    payload = [(n, c, s, proto, out_root, args.log_every) for n, c, s in todo]
    if args.workers > 1:
        pool = mp.get_context("spawn").Pool(args.workers)
        results = pool.imap_unordered(_worker, payload)
    else:
        pool, results = None, map(_worker, payload)
    try:
        for r in results:
            n_done += 1
            el = time.time() - t0
            eta = el / n_done * (len(todo) - n_done)
            print(f"[{n_done}/{len(todo)}] bruit={r['noise']} config={r['config']} seed={r['seed']} "
                  f"retour éval={r['eval_return_mean']:.1f} ({r['train_seconds']:.0f}s) | "
                  f"écoulé {el / 60:.0f} min, reste ~{eta / 60:.0f} min", flush=True)
    finally:
        if pool is not None:
            pool.terminate()
    print("Terminé. Étape suivante : python scripts/run_campaign.py --collect")


if __name__ == "__main__":
    main()
