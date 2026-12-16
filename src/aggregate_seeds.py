import json, numpy as np
files = ["results/calibration_recon_sdvae.json",
         "results/calibration_recon_sdvae_s1.json", "results/calibration_recon_sdvae_s2.json"]
runs = [json.load(open(f)) for f in files]
for s in runs[0]["sets"]:
    print(s)
    for th in runs[0]["sets"][s]:
        fc = np.array([r["sets"][s][th]["fakes_caught"] for r in runs]) * 100
        fa = np.array([r["sets"][s][th]["real_false_alarm"] for r in runs]) * 100
        print(f"  {th:12s} fakes caught {fc.mean():5.1f} ± {fc.std():4.1f}% | "
              f"false alarms {fa.mean():4.1f} ± {fa.std():3.1f}%")
