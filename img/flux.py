"""Imágenes de un video de estudio (22/11/2026): FLUX.2-klein-4B en Modal desde el 28/11 (antes schnell; klein no deforma
a los acostados y es más barato: ~1 s por imagen en L40S).
Uso: modal run img/flux.py --prompts practicas/img/<id>.json --outdir imgs
El json trae {"estilo": 0-3, "imgs": {clave: escena}}; sale imgs/<n>.png en el mismo orden + imgs/claves.json."""
import modal, json, os, pathlib, time

app = modal.App("sp777-img")
vol = modal.Volume.from_name("flux-cache", create_if_missing=True)
img = (modal.Image.debian_slim(python_version="3.11").apt_install("git")  # klein necesita diffusers de git (28/11)
       .pip_install("torch", "transformers", "accelerate", "sentencepiece", "protobuf", "peft", "huggingface_hub",
                    "git+https://github.com/huggingface/diffusers.git@ffd566461df1ab130c46bee8b0131469bcc756ed")
       .env({"HF_HOME": "/cache"}))

ESTILOS = [  # uno por video, rotando (Matías eligió estos cuatro)
    "Antique hand-painted watercolor and ink book illustration, early 1900s, cream paper, sepia and muted red, fine linework.",
    "Flat 2D Persian miniature painting, hand-painted gouache, not a photograph, intricate patterns, lapis blue and gold.",
    "Modern minimal flat vector illustration, not a photograph, soft pastel palette, simple shapes, clean light background.",
    "Soft modern watercolor, loose brushstrokes, gentle light, airy pale background.",
]
ANAT = "Anatomically correct person: one head with a face, two arms, two legs, whole body inside the frame."  # 25/11: va antes de la escena (T5 corta a 256 tokens)
COMUN = " Everyone fully clothed in modest traditional clothing, calm dignified posture, non-sensual, natural hands."
SEMILLA = int(os.environ.get("SEMILLA", "11"))  # 25/11: otra semilla para rehacer los deformes


@app.function(image=img, gpu="L40S", volumes={"/cache": vol}, timeout=900)
def generar(prompts: list, semilla: int = 11) -> list:
    import torch, io
    from diffusers import DiffusionPipeline
    pipe = DiffusionPipeline.from_pretrained("black-forest-labs/FLUX.2-klein-4B", torch_dtype=torch.bfloat16).to("cuda")
    out = []
    for i, p in enumerate(prompts):
        im = pipe(prompt=p, width=768, height=1344, num_inference_steps=4, guidance_scale=1.0,
                  generator=torch.Generator("cuda").manual_seed(semilla + i)).images[0]
        b = io.BytesIO(); im.save(b, "PNG"); out.append(b.getvalue())
    return out


@app.local_entrypoint()
def main(prompts: str, outdir: str):
    d = json.load(open(prompts)); est = ESTILOS[int(d.get("estilo", 0)) % len(ESTILOS)]
    claves = list(d["imgs"]); o = pathlib.Path(outdir); o.mkdir(parents=True, exist_ok=True)
    t = time.time()
    for i, b in enumerate(generar.remote([f"{est} {ANAT} {d['imgs'][k]}{COMUN}" for k in claves], int(d.get("semilla", SEMILLA)))):
        (o / f"{i}.png").write_bytes(b)
    (o / "claves.json").write_text(json.dumps(claves))
    print(f"{len(claves)} imágenes en {round(time.time() - t)} s")
