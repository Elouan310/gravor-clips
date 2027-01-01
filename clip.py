"""Fabrique un clip vertical cale sur les basses. Usage : clip.py son.mp3 commande.json dossier_visuels police.ttf sortie.mp4"""
import glob, json, subprocess, sys
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

L, H, IPS, SR = 720, 1280, 30, 22050
ROUGE, NOIR, OS = (224, 38, 27), (18, 13, 12), (246, 236, 228)
MAX_MO = 44  # Apps Script refuse les fichiers de plus de 50 Mo


def lire_son(chemin):
    brut = subprocess.run(['ffmpeg', '-v', 'error', '-i', chemin, '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'],
                          capture_output=True, check=True).stdout
    son = np.frombuffer(brut, np.float32)
    if len(son) < SR * 5:
        sys.exit('Son trop court : moins de 5 secondes.')
    if len(son) > SR * 600:
        sys.exit('Son trop long : plus de 10 minutes.')
    return son


def analyser(son):
    """Pour chaque image : force de la basse (0 a 1), coup de kick, et passage fort ou calme."""
    pas, fen = SR // IPS, 2048
    n = len(son) // pas
    plein = np.pad(son, (fen // 2, fen))
    freq = np.fft.rfftfreq(fen, 1 / SR)
    grave = (freq > 25) & (freq < 130)
    han = np.hanning(fen)
    e = np.array([np.abs(np.fft.rfft(plein[i * pas:i * pas + fen] * han))[grave].mean() for i in range(n)])
    e = np.clip(e / (np.percentile(e, 95) + 1e-9), 0, 1)
    moy = np.convolve(e, np.ones(IPS) / IPS, 'same')
    haut, bas = 0.55 * np.percentile(moy, 90), 0.35 * np.percentile(moy, 90)
    fort, etat = np.zeros(n, bool), False
    for i, v in enumerate(moy):
        etat = v > (bas if etat else haut)
        fort[i] = etat
    montee = np.diff(e, prepend=0)
    kick, dernier = np.zeros(n, bool), -99
    for i in range(n):
        if montee[i] > 0.12 and e[i] > 0.3 and i - dernier >= 6:
            kick[i], dernier = True, i
    return e, kick, fort


def police(chemin, texte, largeur, maxi):
    t = maxi
    while t > 20 and ImageFont.truetype(chemin, t).getlength(texte) > largeur:
        t -= 2
    return ImageFont.truetype(chemin, t)


def disque(chemin, nom):
    """Disque de fonte en RVBA, 900 x 900."""
    T = 900
    yy, xx = np.mgrid[0:T, 0:T].astype(np.float32)
    d = np.hypot(xx - T / 2, yy - T / 2)
    lum = np.clip(1.15 - (xx + yy) / (2 * T) * 1.1, .15, 1)[..., None]
    rvb = np.array([62, 50, 47], np.float32) * lum
    for r, ep in [(372, 5), (236, 5), (438, 3)]:
        rvb[np.abs(d - r) < ep] *= .35
    metal = (d < 92) & (d > 66)
    rvb[metal] = (np.array([246, 236, 228], np.float32) * np.clip(1.3 - (xx + yy) / (2 * T) * 1.6, .25, 1)[..., None])[metal]
    alpha = (np.clip(446 - d, 0, 1) * np.clip(d - 65, 0, 1) * 255)
    im = Image.fromarray(np.dstack([rvb, alpha]).astype(np.uint8), 'RGBA')
    f = ImageFont.truetype(chemin, 84)
    mots = [nom[:12], 'ENCORE', nom[:12], 'ENCORE']
    for k, mot in enumerate(mots):
        larg = [f.getlength(c) + 7 for c in mot]
        a = k * 90 - 45 - np.degrees(sum(larg) / 2 / 304)
        for c, w in zip(mot, larg):
            a += np.degrees(w / 2 / 304)
            cal = Image.new('RGBA', (T, T))
            ImageDraw.Draw(cal).text((T / 2, T / 2 - 304), c, font=f, fill=OS + (255,), anchor='mm')
            im.alpha_composite(cal.rotate(-a, Image.BICUBIC))
            a += np.degrees(w / 2 / 304)
    return np.asarray(im).astype(np.float32)


def bichromie(chemin):
    im = Image.open(chemin).convert('L')
    k = max(L * 1.15 / im.width, H * 1.15 / im.height)
    g = np.asarray(im.resize((int(im.width * k) + 1, int(im.height * k) + 1))).astype(np.float32)
    lo, hi = np.percentile(g, [3, 97])
    g = np.clip((g - lo) / (hi - lo + 1e-6), 0, 1)
    table = np.stack([np.interp(np.linspace(0, 1, 256), [0, .5, 1], [NOIR[c], ROUGE[c], OS[c]]) for c in range(3)], 1)
    return table[(g * 255).astype(np.uint8)].astype(np.uint8)


def texte_image(chemin, nom, titre):
    im = Image.new('RGBA', (L, H))
    d = ImageDraw.Draw(im)
    d.text((44, H - 196), nom, font=police(chemin, nom, L - 88, 190), fill=OS + (255,), anchor='ls')
    d.text((46, H - 126), titre, font=police(chemin, titre, L - 92, 50), fill=OS + (255,), anchor='ls')
    return np.asarray(im).astype(np.float32)


def poser(fond, calque):
    a = calque[..., 3:] / 255
    return fond * (1 - a) + calque[..., :3] * a


def main():
    son_f, cmd_f, visuels, pol, sortie = sys.argv[1:6]
    cmd = json.load(open(cmd_f, encoding='utf-8'))
    nom, titre = str(cmd['artiste']).upper()[:24], str(cmd['titre'])[:80]
    son = lire_son(son_f)
    basse, kick, fort = analyser(son)
    plaque, txt = disque(pol, nom), texte_image(pol, nom, titre)
    photos = [bichromie(p) for p in sorted(glob.glob(visuels + '/*')) if p.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))][:8]
    duree = len(basse) / IPS
    debit = int(min(5000, MAX_MO * 8192 * .94 / duree - 192))
    ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{L}x{H}', '-r', str(IPS), '-i', '-',
                           '-i', son_f, '-map', '0:v', '-map', '1:a', '-vf', 'scale=1080:1920:flags=bicubic', '-c:v', 'libx264', '-preset', 'veryfast',
                           '-b:v', f'{debit}k', '-maxrate', f'{int(debit * 1.3)}k', '-bufsize', f'{debit * 2}k', '-pix_fmt', 'yuv420p', '-g', '60',
                           '-c:a', 'aac', '-b:a', '192k', '-ar', '44100', '-movflags', '+faststart', '-shortest', sortie], stdin=subprocess.PIPE)
    hasard = np.random.default_rng(7)
    choc, nb, ondes, angle = 0., 0, [], 0.
    degrade = np.linspace(0, 1, H, dtype=np.float32)[:, None, None] ** 2.2
    for i in range(len(basse)):
        if kick[i]:
            choc, nb = 1., nb + 1
            if fort[i]:
                ondes.append(0)
        ondes = [o + 1 for o in ondes if o < 14]
        angle += .25 + 2.2 * choc * fort[i]
        # un visuel un bloc de 8 kicks sur deux, si tu en as fourni
        photo = photos[(nb // 16) % len(photos)] if photos and (nb // 8) % 2 == 1 else None
        zoom = 1 + .07 * choc
        sec = (14 if fort[i] else 2) * choc
        dx, dy = hasard.uniform(-sec, sec, 2)
        if photo is not None:
            ph, pl = photo.shape[:2]
            M = np.float32([[zoom, 0, L / 2 - pl / 2 * zoom + dx], [0, zoom, H / 2 - ph / 2 * zoom + dy]])
            im = cv2.warpAffine(photo, M, (L, H), borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
            if not fort[i]:
                im *= .45
        else:
            im = np.empty((H, L, 3), np.float32)
            im[:] = ROUGE if fort[i] else NOIR
            cx, cy = L * .56 + dx, H * .40 + dy
            for o in ondes:
                cv2.circle(im, (int(cx), int(cy)), int(400 + o * 26), NOIR, max(1, 16 - o), cv2.LINE_AA)
            e = (.94 if fort[i] else .78) * zoom
            M = cv2.getRotationMatrix2D((450, 450), -angle, e)
            M[:, 2] += (cx - 450, cy - 450)
            p = cv2.warpAffine(plaque, M, (L, H), flags=cv2.INTER_LINEAR)
            if not fort[i]:
                p[..., :3] *= .35 + .65 * basse[i]
            im = poser(im, p)
        im *= 1 - .75 * degrade
        im = poser(im, txt)
        if fort[i] and not fort[i - 1]:  # flash a l'entree de chaque drop
            im = im * .2 + np.array(OS, np.float32) * .8
        ff.stdin.write(np.clip(im, 0, 255).astype(np.uint8).tobytes())
        choc *= .78
    ff.stdin.close()
    if ff.wait():
        sys.exit('ffmpeg a echoue')
    print('OK', round(duree), 's', int(kick.sum()), 'kicks')


main()
