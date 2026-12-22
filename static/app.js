"use strict";
/* Yerel Sesli Asistan — arayüz.
   Tüm veriler bu bilgisayardaki sunucudan (127.0.0.1) gelir, dış bağlantı yoktur. */

const $ = (s) => document.querySelector(s);

const durum = {
  durum: "hazir",
  dinleme: false,
  ayarlar: {},
  bilesenler: {},
  hafiza: [],
  dokum: [],
  aktifTur: null,
  sonOturum: null,
  plan: null,
};

/* ============================================================== Küre */
const RENKLER = {
  hazir:     [62, 230, 208],
  dinliyor:  [76, 196, 255],
  duyuyor:   [255, 77, 141],
  anliyor:   [167, 123, 255],
  dusunuyor: [167, 123, 255],
  konusuyor: [61, 255, 160],
};
const DAVRANIS = {
  //            hız  dalga  yarıçap parlaklık
  hazir:     [0.12, 0.06, 1.00, 0.62],
  dinliyor:  [0.22, 0.10, 1.00, 0.85],
  duyuyor:   [0.32, 0.20, 1.04, 1.00],
  anliyor:   [0.85, 0.10, 0.90, 0.95],
  dusunuyor: [1.25, 0.08, 0.84, 0.95],
  konusuyor: [0.30, 0.16, 1.00, 1.00],
};

const Kure = (() => {
  const tuval = $("#kure");
  const ctx = tuval.getContext("2d");
  const N = 850;
  const noktalar = [];
  const altin = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < N; i++) {
    const y = 1 - (i / (N - 1)) * 2;
    const r = Math.sqrt(1 - y * y);
    const f = i * altin;
    noktalar.push({ x: Math.cos(f) * r, y, z: Math.sin(f) * r, s: Math.random() * Math.PI * 2 });
  }
  const yorungeler = [0, 1, 2].map((i) => ({ egim: 0.5 + i * 0.7, faz: i * 2.1, hiz: 1.6 + i * 0.5 }));
  let halkalar = [];

  let w = 0, h = 0, dpr = 1;
  let t = 0, donus = 0;
  let renk = RENKLER.hazir.slice();
  let p = DAVRANIS.hazir.slice();
  let seviye = 0, hedefSeviye = 0, sonHalka = 0;
  let durumAdi = "hazir";
  let yorungeGorunum = 0;

  function boyutla() {
    const k = tuval.getBoundingClientRect();
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    w = Math.max(1, k.width); h = Math.max(1, k.height);
    tuval.width = Math.round(w * dpr); tuval.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  window.addEventListener("resize", boyutla);

  function durumAyarla(d) { durumAdi = d in RENKLER ? d : "hazir"; }
  function seviyeVer(v) { hedefSeviye = Math.max(hedefSeviye, v); }

  let onceki = performance.now();
  function kare(simdi) {
    const dt = Math.min(0.05, (simdi - onceki) / 1000);
    onceki = simdi;
    t += dt;

    const hedefRenk = RENKLER[durumAdi];
    const hedefP = DAVRANIS[durumAdi];
    for (let i = 0; i < 3; i++) renk[i] += (hedefRenk[i] - renk[i]) * Math.min(1, dt * 4);
    for (let i = 0; i < 4; i++) p[i] += (hedefP[i] - p[i]) * Math.min(1, dt * 3);

    seviye += (hedefSeviye - seviye) * Math.min(1, dt * 14);
    hedefSeviye *= Math.pow(0.02, dt);       // olay gelmezse hızla sön
    const dinlemeDurumu = durumAdi === "dinliyor" || durumAdi === "duyuyor";
    const lv = (dinlemeDurumu || durumAdi === "konusuyor") ? seviye : 0;
    yorungeGorunum += ((durumAdi === "dusunuyor" || durumAdi === "anliyor" ? 1 : 0) - yorungeGorunum) * Math.min(1, dt * 3);

    donus += dt * p[0] * (1 + lv * 1.5);
    const egim = Math.sin(t * 0.27) * 0.35;

    if (dinlemeDurumu && lv > 0.42 && t - sonHalka > 0.28) {
      halkalar.push({ r: 1.0, a: 0.5 * lv });
      sonHalka = t;
    }

    ctx.clearRect(0, 0, w, h);
    const cx = w / 2, cy = h / 2;
    const nefes = 1 + Math.sin(t * 1.3) * 0.025;
    const R = Math.min(w, h / 1.2) * 0.36 * p[2] * nefes * (1 + lv * 0.10);
    const [cr, cg, cb] = renk.map((v) => Math.round(v));

    // Hale
    const hale = ctx.createRadialGradient(cx, cy, R * 0.2, cx, cy, Math.min(R * 1.8, h / 2, w / 2));
    hale.addColorStop(0, `rgba(${cr},${cg},${cb},${0.16 * p[3] + lv * 0.12})`);
    hale.addColorStop(1, `rgba(${cr},${cg},${cb},0)`);
    ctx.fillStyle = hale;
    ctx.fillRect(0, 0, w, h);

    // Ses halkaları
    halkalar = halkalar.filter((k) => k.a > 0.01);
    for (const k of halkalar) {
      k.r += dt * 0.9; k.a *= Math.pow(0.12, dt);
      ctx.beginPath();
      ctx.arc(cx, cy, R * k.r, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(${cr},${cg},${cb},${k.a})`;
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }

    ctx.globalCompositeOperation = "lighter";
    const cosY = Math.cos(donus), sinY = Math.sin(donus);
    const cosX = Math.cos(egim), sinX = Math.sin(egim);
    const dalga = p[1] + lv * 0.55;
    for (let i = 0; i < N; i++) {
      const n = noktalar[i];
      const g = Math.sin(n.x * 3.1 + t * 1.9 + n.s) * Math.sin(n.y * 3.7 - t * 1.4) * Math.cos(n.z * 2.9 + t * 1.1);
      const d = 1 + dalga * g + (durumAdi === "konusuyor" ? lv * 0.08 * Math.sin(t * 9 + n.y * 6) : 0);
      let x = n.x * d, y = n.y * d, z = n.z * d;
      const x1 = x * cosY - z * sinY, z1 = x * sinY + z * cosY;
      const y1 = y * cosX - z1 * sinX, z2 = y * sinX + z1 * cosX;
      const persp = 2.8 / (2.8 - z2);
      const sx = cx + x1 * R * persp, sy = cy + y1 * R * persp;
      const derinlik = (z2 + 1.2) / 2.4;
      const a = (0.10 + 0.85 * derinlik * derinlik) * p[3];
      const boy = (0.55 + 1.35 * derinlik) * persp * (1 + lv * 0.4);
      ctx.fillStyle = `rgba(${cr},${cg},${cb},${a.toFixed(3)})`;
      ctx.beginPath();
      ctx.arc(sx, sy, boy, 0, Math.PI * 2);
      ctx.fill();
    }

    // Düşünürken dolanan yörüngeler
    if (yorungeGorunum > 0.02) {
      for (const y of yorungeler) {
        const ay = t * y.hiz + y.faz;
        for (let k = 0; k < 14; k++) {
          const aci = ay - k * 0.09;
          const ox = Math.cos(aci) * 1.45, oz = Math.sin(aci) * 1.45;
          const oy = oz * Math.sin(y.egim), oz2 = oz * Math.cos(y.egim);
          const persp = 2.8 / (2.8 - oz2 * 0.6);
          ctx.fillStyle = `rgba(${cr},${cg},${cb},${(0.8 * (1 - k / 14) * yorungeGorunum).toFixed(3)})`;
          ctx.beginPath();
          ctx.arc(cx + ox * R * persp, cy + oy * R * persp, (2.2 - k * 0.12) * persp, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
    ctx.globalCompositeOperation = "source-over";
    requestAnimationFrame(kare);
  }

  boyutla();
  requestAnimationFrame(kare);
  return { durumAyarla, seviyeVer, boyutla };
})();

/* ============================================================== Yardımcılar */
async function api(yol, secenek = {}) {
  const ayar = { method: secenek.method || "GET", headers: {} };
  if (secenek.govde !== undefined) {
    ayar.method = secenek.method || "POST";
    ayar.headers["Content-Type"] = "application/json";
    ayar.body = JSON.stringify(secenek.govde);
  }
  const yanit = await fetch(yol, ayar);
  if (!yanit.ok) throw new Error(`${yol}: ${yanit.status}`);
  return yanit.json();
}

function bildir(metin, tur = "bilgi", sure = 4500) {
  const kutu = document.createElement("div");
  kutu.className = `bildirim ${tur}`;
  kutu.textContent = metin;
  $("#bildirimler").appendChild(kutu);
  while ($("#bildirimler").children.length > 3) $("#bildirimler").firstChild.remove();
  setTimeout(() => { kutu.classList.add("gidiyor"); setTimeout(() => kutu.remove(), 350); }, sure);
}

function bildirEylem(metin, dugme, eylem, sure = 15000) {
  const kutu = document.createElement("div");
  kutu.className = "bildirim hata";
  kutu.append(document.createTextNode(metin));
  const b = document.createElement("button");
  b.type = "button";
  b.textContent = dugme;
  b.addEventListener("click", () => { kutu.remove(); eylem(); });
  kutu.append(b);
  $("#bildirimler").appendChild(kutu);
  setTimeout(() => { kutu.classList.add("gidiyor"); setTimeout(() => kutu.remove(), 350); }, sure);
}

function rgbAyarla(d) {
  const r = RENKLER[d] || RENKLER.hazir;
  document.documentElement.style.setProperty("--vurgu", r.join(", "));
}

/* ============================================================== Durum ve arayüz */
const DURUM_METNI = {
  hazir: "Hazır", dinliyor: "Dinliyorum", duyuyor: "Seni duyuyorum",
  anliyor: "Anlıyorum", dusunuyor: "Düşünüyorum", konusuyor: "Konuşuyorum",
};

function durumGoster(d, dinleme) {
  durum.durum = d;
  if (typeof dinleme === "boolean") durum.dinleme = dinleme;
  document.body.dataset.durum = d;
  document.body.classList.toggle("dinleme", durum.dinleme);
  $("#durumYazi").textContent = DURUM_METNI[d] || d;
  $("#anaBtnYazi").textContent = durum.dinleme ? "Durdur" : "Sohbeti başlat";
  Kure.durumAyarla(d);
  rgbAyarla(d);
  let ipucu = "Başlattıktan sonra konuşman yeterli. Sustuğunda cevap verir.";
  if (d === "konusuyor") ipucu = "Sözünü kesmek için küreye tıkla (Esc).";
  else if (d === "dusunuyor") ipucu = "Vazgeçmek için küreye tıkla (Esc).";
  else if (durum.dinleme) ipucu = "Konuş, sonra kısa bir süre sus. Bitirince Durdur'a bas (Boşluk).";
  $("#ipucu").textContent = ipucu;
  if (d === "duyuyor") $("#altyazi").classList.add("eski");
}

function adGoster() {
  const ad = durum.ayarlar.asistan_adi || "Asistan";
  $("#asistanAdi").textContent = ad;
  document.title = ad;
  $("#sesBtn").setAttribute("aria-pressed", durum.ayarlar.sesli_cevap ? "true" : "false");
}

const BILESEN_ADI = { whisper: "Ses tanıma", ollama: "Dil modeli", piper: "Ses", mikrofon: "Mikrofon", bilgi: "Bilgi bankası" };
function bilesenleriGoster() {
  for (const cip of document.querySelectorAll(".cip")) {
    const ad = cip.dataset.ad;
    const b = durum.bilesenler[ad] || { durum: "bekliyor", bilgi: "" };
    cip.dataset.durum = b.durum;
    const durumYazi = { hazir: "hazır", yukleniyor: "yükleniyor", hata: "sorun var", bekliyor: "bekliyor",
      uyari: "kısmen hazır", kapali: "kapalı" }[b.durum] || b.durum;
    cip.title = `${BILESEN_ADI[ad]}: ${durumYazi}${b.bilgi ? " — " + b.bilgi : ""}${b.durum === "hata" ? "\n(Tekrar denemek için tıkla)" : ""}`;
  }
}

/* ---------- döküm */
function turElemani(tur) {
  const kutu = document.createElement("div");
  kutu.className = "tur";
  kutu.dataset.id = tur.id;
  const zaman = document.createElement("div");
  zaman.className = "tur-zaman";
  zaman.textContent = tur.zaman + (tur.kaynak === "yazi" ? " · yazı" : "");
  const soru = document.createElement("p");
  soru.className = "tur-soru";
  soru.innerHTML = "<b>Sen</b>";
  soru.append(document.createTextNode(tur.soru));
  const cevap = document.createElement("p");
  cevap.className = "tur-cevap";
  kutu.append(zaman, soru, cevap);
  cevapYaz(kutu, tur);
  return kutu;
}

function cevapYaz(kutu, tur) {
  const cevap = kutu.querySelector(".tur-cevap");
  cevap.innerHTML = "";
  const etiket = document.createElement("b");
  etiket.textContent = durum.ayarlar.asistan_adi || "Asistan";
  cevap.append(etiket);
  if (tur.hata && !tur.cevap) {
    cevap.classList.add("hata");
    cevap.append(document.createTextNode(tur.hata));
  } else {
    cevap.classList.remove("hata");
    cevap.append(document.createTextNode(tur.cevap || "…"));
  }
  if (tur.kesildi) {
    const not = document.createElement("span");
    not.className = "tur-not";
    not.textContent = "yarıda kesildi";
    cevap.append(not);
  }
  let kaynak = kutu.querySelector(".tur-bilgi");
  if (tur.bilgi && tur.bilgi.length) {
    if (!kaynak) {
      kaynak = document.createElement("div");
      kaynak.className = "tur-bilgi";
      kutu.append(kaynak);
    }
    const dosyalar = [...new Set(tur.bilgi.map((b) => b.dosya))];
    kaynak.textContent = "Bakılan bilgi maddeleri: " + dosyalar.map((d) =>
      d.replace(/\.txt$/i, "") + " " + tur.bilgi.filter((b) => b.dosya === d).map((b) => b.no).join(", ")).join("; ");
    kaynak.title = tur.bilgi.map((b) => `${b.no}. ${b.soru}  (${b.dosya})`).join("\n");
  } else if (kaynak) kaynak.remove();
}

function dokumeEkle(tur, kaydir = true) {
  const dokum = $("#dokum");
  $("#dokumBos").style.display = "none";
  if (tur.oturum && tur.oturum !== durum.sonOturum) {
    durum.sonOturum = tur.oturum;
    const ayrac = document.createElement("div");
    ayrac.className = "ayrac";
    ayrac.textContent = "Sohbet · " + (tur.zaman || "").slice(0, 5);
    dokum.append(ayrac);
  }
  dokum.append(turElemani(tur));
  if (kaydir) dokum.scrollTop = dokum.scrollHeight;
}

function dokumuCiz() {
  const dokum = $("#dokum");
  dokum.querySelectorAll(".tur, .ayrac").forEach((e) => e.remove());
  durum.sonOturum = null;
  $("#dokumBos").style.display = durum.dokum.length ? "none" : "";
  for (const tur of durum.dokum) dokumeEkle(tur, false);
  dokum.scrollTop = dokum.scrollHeight;
}

/* ---------- altyazı */
function altyaziSen(metin) {
  $("#altyazi").classList.remove("eski");
  $("#altyaziSen").textContent = metin;
  $("#altyaziAsistan").textContent = "";
}
function altyaziAsistan(metin, ekle) {
  const el = $("#altyaziAsistan");
  el.textContent = ekle ? el.textContent + metin : metin;
}

/* ============================================================== Olaylar (WebSocket) */
function olayIsle(m) {
  switch (m.tip) {
    case "anlik":
      durum.ayarlar = m.ayarlar || {};
      durum.bilesenler = m.bilesenler || {};
      durum.hafiza = m.hafiza || [];
      durum.dokum = m.dokum || [];
      adGoster();
      bilesenleriGoster();
      dokumuCiz();
      durumGoster(m.durum, m.dinleme);
      break;
    case "durum":
      durumGoster(m.durum, m.dinleme);
      break;
    case "seviye":
      if (m.kaynak === "mik" && (durum.durum === "dinliyor" || durum.durum === "duyuyor")) Kure.seviyeVer(m.deger);
      if (m.kaynak === "tts") Kure.seviyeVer(m.deger);
      break;
    case "bilesenler":
      durum.bilesenler = m.bilesenler;
      bilesenleriGoster();
      if ($("#ayarPerde").classList.contains("acik")) bilgiDurumunuGoster();
      break;
    case "kullanici": {
      const tur = { id: m.id, oturum: m.oturum, soru: m.metin, cevap: "", kaynak: m.kaynak, zaman: m.zaman };
      durum.aktifTur = tur;
      durum.dokum.push(tur);
      dokumeEkle(tur);
      altyaziSen(m.metin);
      break;
    }
    case "cevap_parca":
      if (durum.aktifTur && durum.aktifTur.id === m.id) {
        durum.aktifTur.cevap += m.metin;
        altyaziAsistan(m.metin, true);
        const kutu = document.querySelector(`.tur[data-id="${m.id}"]`);
        if (kutu) cevapYaz(kutu, durum.aktifTur);
      }
      break;
    case "cevap_bitti": {
      const tur = durum.dokum.find((t) => t.id === m.id);
      if (tur) {
        tur.cevap = m.metin; tur.kesildi = m.kesildi; tur.hata = m.hata; tur.bilgi = m.bilgi || [];
        const kutu = document.querySelector(`.tur[data-id="${m.id}"]`);
        if (kutu) cevapYaz(kutu, tur);
      }
      if (m.metin) altyaziAsistan(m.metin, false);
      else if (m.hata) altyaziAsistan("", false);
      durum.aktifTur = null;
      break;
    }
    case "ayarlar":
      durum.ayarlar = m.ayarlar;
      adGoster();
      break;
    case "plan":
      durum.plan = m.plan;
      planCiz();
      break;
    case "hafiza":
      durum.hafiza = m.liste;
      hafizaCiz();
      break;
    case "duyulmadi":
      bildir("Ne dediğini anlayamadım, tekrar söyler misin?", "bilgi", 2500);
      break;
    case "hata":
      bildir(m.mesaj, "hata", 7000);
      break;
    case "evren_sartlar":
      durum.sartSurum = m.surum;
      bildirEylem(m.mesaj, "Şartları oku", sartlariAc);
      break;
    case "bilgi":
      bildir(m.mesaj, "bilgi");
      break;
  }
}

let soket = null;
let yenidenDeneme = 500;
function baglan() {
  soket = new WebSocket(`ws://${location.host}/ws`);
  soket.onmessage = (e) => { try { olayIsle(JSON.parse(e.data)); } catch (hata) { console.error(hata); } };
  soket.onopen = () => { yenidenDeneme = 500; };
  soket.onclose = () => {
    setTimeout(baglan, yenidenDeneme);
    yenidenDeneme = Math.min(5000, yenidenDeneme * 1.6);
  };
}
setInterval(() => { if (soket && soket.readyState === 1) soket.send("p"); }, 15000);

/* ============================================================== Kontroller */
async function anaButon() {
  const btn = $("#anaBtn");
  btn.disabled = true;
  try {
    if (durum.dinleme) await api("/api/durdur", { govde: {} });
    else {
      const r = await api("/api/baslat", { govde: {} });
      if (!r.ok) bildir("Mikrofon açılamadı. Ayarlardan mikrofonu kontrol et.", "hata");
    }
  } catch (e) {
    bildir("Sunucuya ulaşılamadı: " + e.message, "hata");
  } finally {
    btn.disabled = false;
    btn.blur();
  }
}

function sustur() {
  if (durum.durum === "konusuyor" || durum.durum === "dusunuyor") api("/api/sustur", { govde: {} }).catch(() => {});
}

$("#anaBtn").addEventListener("click", anaButon);
$("#kure").addEventListener("click", sustur);

$("#yaziForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const girdi = $("#yaziGirdi");
  const metin = girdi.value.trim();
  if (!metin) return;
  girdi.value = "";
  api("/api/yazi", { govde: { metin } }).catch((h) => bildir(h.message, "hata"));
});

$("#sesBtn").addEventListener("click", async () => {
  const yeni = !durum.ayarlar.sesli_cevap;
  if (!yeni) sustur();
  try {
    const r = await api("/api/ayarlar", { govde: { sesli_cevap: yeni } });
    durum.ayarlar = r.ayarlar;
    adGoster();
    bildir(yeni ? "Cevaplar sesli okunacak." : "Cevaplar yalnızca yazılı gelecek.", "bilgi", 2000);
  } catch (h) { bildir(h.message, "hata"); }
});

async function kayitAc() {
  try {
    const r = await api("/api/kayit_ac", { govde: {} });
    if (!r.ok) bildir("Dosya açılamadı: " + r.yol, "hata");
  } catch (h) { bildir(h.message, "hata"); }
}
$("#kayitBtn").addEventListener("click", kayitAc);
$("#kayitBtn2").addEventListener("click", kayitAc);

$("#bilesenler").addEventListener("click", (e) => {
  const cip = e.target.closest(".cip");
  if (!cip) return;
  const b = durum.bilesenler[cip.dataset.ad] || {};
  if (b.bilgi) bildir(`${BILESEN_ADI[cip.dataset.ad]}: ${b.bilgi}`, b.durum === "hata" ? "hata" : "bilgi", 6000);
  if (b.durum === "hata" && cip.dataset.ad !== "mikrofon") api("/api/yenile", { govde: {} }).catch(() => {});
});

/* ---------- paneller */
function panelAc(id, ac) {
  const el = document.getElementById(id);
  const acik = ac === undefined ? !el.classList.contains("acik") : ac;
  el.classList.toggle("acik", acik);
  el.setAttribute("aria-hidden", acik ? "false" : "true");
  return acik;
}
$("#dokumBtn").addEventListener("click", () => panelAc("dokumPanel"));
document.querySelectorAll("[data-kapat]").forEach((b) =>
  b.addEventListener("click", () => panelAc(b.dataset.kapat, false)));
$("#ayarPerde").addEventListener("click", (e) => { if (e.target.id === "ayarPerde") panelAc("ayarPerde", false); });
$("#sartPerde").addEventListener("click", (e) => { if (e.target.id === "sartPerde") panelAc("sartPerde", false); });

/* ---------- EVREN kullanım şartları: onay yalnızca kullanıcı düğmeye basınca gönderilir */
async function sartlariAc() {
  const metin = $("#sartMetin"), kabul = $("#sartKabulBtn");
  metin.textContent = "Yükleniyor…";
  kabul.disabled = true;
  $("#sartSurum").textContent = "";
  panelAc("sartPerde", true);
  try {
    const r = await api("/api/evren/sartlar");
    if (!r.ok) { metin.textContent = r.hata; return; }
    metin.textContent = r.metin || "(EVREN boş bir metin döndürdü)";
    durum.sartSurum = r.surum || durum.sartSurum || 1;
    $("#sartSurum").textContent = "Sürüm " + durum.sartSurum;
    kabul.disabled = false;
  } catch (h) { metin.textContent = "Şart metni alınamadı: " + h.message; }
}
$("#evrenSartBtn").addEventListener("click", sartlariAc);
$("#sartKabulBtn").addEventListener("click", async () => {
  const b = $("#sartKabulBtn");
  b.disabled = true;
  try {
    const r = await api("/api/evren/sartlar_kabul", { govde: { surum: durum.sartSurum || 1 } });
    if (!r.ok) { bildir(r.hata, "hata", 8000); b.disabled = false; return; }
    panelAc("sartPerde", false);
    bildir("Şartları onayladın. Bundan sonra EVREN sesi kullanılacak.", "bilgi", 4000);
    api("/api/ses_test", { govde: {} }).catch(() => {});
  } catch (h) { bildir(h.message, "hata"); b.disabled = false; }
});

document.addEventListener("keydown", (e) => {
  const yaziyor = ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName);
  if (e.key === "Escape") {
    if ($("#sartPerde").classList.contains("acik")) panelAc("sartPerde", false);
    else if ($("#ayarPerde").classList.contains("acik")) panelAc("ayarPerde", false);
    else if ($("#dokumPanel").classList.contains("acik")) panelAc("dokumPanel", false);
    else sustur();
  } else if (e.code === "Space" && !yaziyor && !$("#ayarPerde").classList.contains("acik")
             && !$("#sartPerde").classList.contains("acik")) {
    e.preventDefault();
    if (e.repeat) return;
    if (document.activeElement && document.activeElement.tagName === "BUTTON") document.activeElement.blur();
    anaButon();
  }
});

/* ============================================================== Ayarlar */
const form = $("#ayarForm");

function kaydirmaEtiketleri() {
  $("#sessizlikDeger").textContent = Number(form.sessizlik_sn.value).toFixed(1) + " sn";
  const esik = Number(form.vad_esik.value);
  $("#esikDeger").textContent = esik.toFixed(2) + (esik < 0.45 ? " · hassas" : esik > 0.65 ? " · seçici" : " · dengeli");
  $("#hizDeger").textContent = "×" + Number(form.konusma_hizi.value).toFixed(2);
}
["sessizlik_sn", "vad_esik", "konusma_hizi"].forEach((ad) => form[ad].addEventListener("input", kaydirmaEtiketleri));

function cihazSecenekleri(select, liste, varsayilanAdi, secili) {
  select.innerHTML = "";
  const v = document.createElement("option");
  v.value = "";
  v.textContent = "Windows varsayılanı" + (varsayilanAdi ? ` (${varsayilanAdi})` : "");
  select.append(v);
  for (const c of liste) {
    const o = document.createElement("option");
    o.value = String(c.no);
    o.textContent = c.ad;
    select.append(o);
  }
  select.value = secili === null || secili === undefined ? "" : String(secili);
  if (select.value !== (secili === null || secili === undefined ? "" : String(secili))) select.value = "";
}

function hafizaCiz() {
  const ul = $("#hafizaListe");
  ul.innerHTML = "";
  if (!durum.hafiza.length) {
    const li = document.createElement("li");
    li.className = "bos";
    li.textContent = "Henüz hatırlanan bir şey yok.";
    ul.append(li);
    return;
  }
  durum.hafiza.forEach((b, i) => {
    const li = document.createElement("li");
    const span = document.createElement("span");
    span.textContent = b.metin;
    const sil = document.createElement("button");
    sil.type = "button";
    sil.title = "Sil";
    sil.textContent = "×";
    sil.addEventListener("click", async () => {
      try {
        const r = await api(`/api/hafiza/${i}`, { method: "DELETE" });
        durum.hafiza = r.liste;
        hafizaCiz();
      } catch (h) { bildir(h.message, "hata"); }
    });
    li.append(span, sil);
    ul.append(li);
  });
}

async function ayarlariAc() {
  const a = durum.ayarlar;
  form.asistan_adi.value = a.asistan_adi || "";
  form.kullanici_adi.value = a.kullanici_adi || "";
  form.sessizlik_sn.value = a.sessizlik_sn;
  form.vad_esik.value = a.vad_esik;
  form.konusma_hizi.value = a.konusma_hizi;
  form.sesli_cevap.checked = !!a.sesli_cevap;
  form.cevap_uzunlugu.value = a.cevap_uzunlugu;
  form.llm_model.value = a.llm_model;
  form.llm_motor.value = a.llm_motor || "llamacpp";
  form.llm_baglam.value = String(a.llm_baglam || 8192);
  form.llm_kv_tipi.value = a.llm_kv_tipi || "q8_0";
  form.stt_motor.value = a.stt_motor || "whisper";
  form.bilgi_modeli.value = a.bilgi_modeli || "embeddinggemma";
  form.whisper_cihaz.value = a.whisper_cihaz;
  form.tts_motoru.value = a.tts_motoru || "piper";
  form.evren_ses.value = a.evren_ses || "deniz";
  form.evren_anahtar.value = "";
  evrenAlaniniGoster();
  llmAlaniniGoster();
  planYukle();
  form.bilgi_kullan.checked = a.bilgi_kullan !== false;
  bilgiDurumunuGoster();
  form.whisper_model.value = a.whisper_model;
  $("#whisperNot").textContent = "";
  api("/api/whisper_modelleri").then((r) => {
    const indirilen = r.indirilen || [];
    for (const o of form.whisper_model.options) {
      o.disabled = false;
      o.textContent = o.textContent.replace(" (indirilmemiş)", "") + (indirilen.includes(o.value) ? "" : " (indirilmemiş)");
    }
    $("#whisperNot").textContent = "Şu an kullanılan: " + (r.kullanilan || "yükleniyor") +
      ". İndirilmemiş bir modeli seçersen kurulum.bat ile indirmen gerekir.";
  }).catch(() => {});
  kaydirmaEtiketleri();
  hafizaCiz();
  cihazSecenekleri(form.mikrofon, [], null, a.mikrofon);
  cihazSecenekleri(form.hoparlor, [], null, a.hoparlor);
  panelAc("ayarPerde", true);

  api("/api/cihazlar").then((c) => {
    cihazSecenekleri(form.mikrofon, c.girisler || [], c.varsayilan_giris, durum.ayarlar.mikrofon);
    cihazSecenekleri(form.hoparlor, c.cikislar || [], c.varsayilan_cikis, durum.ayarlar.hoparlor);
    if (c.hata) bildir(c.hata, "hata");
  }).catch(() => {});
  api("/api/modeller").then((r) => {
    const dl = $("#modelListesi");
    dl.innerHTML = "";
    for (const m of r.modeller || []) {
      const o = document.createElement("option");
      o.value = m;
      dl.append(o);
    }
  }).catch(() => {});
}
$("#ayarBtn").addEventListener("click", ayarlariAc);

function evrenAlaniniGoster() {
  const evren = form.tts_motoru.value === "evren";
  $("#evrenAlani").hidden = !evren;
  const var_ = !!durum.ayarlar.evren_anahtar_var;
  $("#evrenAnahtarNot").textContent = var_
    ? "Kayıtlı bir anahtar var (gizli tutuluyor). Değiştirmek için yenisini yaz, aynı kalsın istiyorsan boş bırak."
    : "Henüz anahtar kayıtlı değil. EVREN'in API Anahtarları sayfasından aldığın anahtarı buraya yapıştır.";
  $("#evrenAnahtarSil").hidden = !var_;
}
form.tts_motoru.addEventListener("change", evrenAlaniniGoster);

$("#evrenAnahtarSil").addEventListener("click", async () => {
  try {
    const r = await api("/api/ayarlar", { govde: { evren_anahtar: "" } });
    durum.ayarlar = r.ayarlar;
    evrenAlaniniGoster();
    bildir("EVREN API anahtarı silindi.", "bilgi", 2500);
  } catch (h) { bildir(h.message, "hata"); }
});

/* ---------- bilgi bankası */
async function bilgiDurumunuGoster() {
  const el = $("#bilgiDurum");
  try {
    const d = await api("/api/bilgi");
    if (!d.madde) {
      el.textContent = "Bilgi klasöründe henüz soru-cevap dosyası yok.";
      return;
    }
    let arama;
    if (d.anlam) arama = `anlam + kelime araması (${d.model})`;
    else if (d.bilesen && d.bilesen.durum === "yukleniyor") arama = "anlam araması hazırlanıyor…";
    else arama = "yalnızca kelime araması" + (d.hata ? ` — ${d.hata}` : "");
    el.textContent = `${d.madde} madde · ${d.dosyalar.length} dosya (${d.dosyalar.join(", ")}) · ${arama}`;
  } catch (h) { el.textContent = "Durum alınamadı: " + h.message; }
}

$("#bilgiKlasorBtn").addEventListener("click", async () => {
  try {
    const r = await api("/api/bilgi/klasor_ac", { govde: {} });
    if (!r.ok) bildir("Klasör açılamadı: " + r.yol, "hata");
  } catch (h) { bildir(h.message, "hata"); }
});

$("#bilgiYenileBtn").addEventListener("click", async () => {
  try {
    await api("/api/bilgi/yenile", { govde: {} });
    $("#bilgiDurum").textContent = "Okunuyor…";
    setTimeout(bilgiDurumunuGoster, 1500);
  } catch (h) { bildir(h.message, "hata"); }
});

function llmAlaniniGoster() {
  const yerel = form.llm_motor.value === "llamacpp";
  $("#ollamaModelAlani").hidden = yerel;
  const p = durum.plan || {};
  const llm = p.llm || {};
  let not = "";
  if (yerel) {
    const konum = CIHAZ_ADI[llm.cihaz] || (llm.cihaz === "hibrit" ? "Hibrit (GPU + CPU)" : "?");
    const secili = form.llm_secili ? form.llm_secili.value : "";
    not = `llama.cpp · ${secili || llm.ad || "yerel model"} · ${konum}`;
    if (llm.tepe) not += ` · ${Number(llm.tepe).toFixed(2)} GB`;
  } else {
    not = "Ollama kullanılıyor; ayrı bir kurulum ve model gerekir.";
  }
  $("#llmNot").textContent = not;
}

/* ---------- donanım planı */
const BILESEN_TIPI = { stt: "Ses tanıma", tts: "Seslendirme", gomme: "Bilgi vektörleri" };
const CIHAZ_ADI = { gpu: "Ekran kartı", cpu: "İşlemci", hibrit: "Hibrit (GPU + CPU)", bulut: "Bulut", kapali: "Kapalı" };

function planCiz() {
  const el = $("#planKart");
  if (!el) return;
  const p = durum.plan;
  if (!p || !p.gpu) {
    el.innerHTML = '<p class="plan-bos">Plan henüz hazır değil.</p>';
    return;
  }
  const butce = Number(p.butce_mb || 0);
  const tepe = Number(p.tepe_mb || 0);
  const oran = butce ? Math.min(100, Math.round((tepe / butce) * 100)) : 0;
  const gpuAdi = typeof p.gpu === "string" ? p.gpu : ((p.gpu && (p.gpu.ad || p.gpu.name)) || "Ekran kartı");
  const parcalar = [];
  parcalar.push(`<div class="plan-baslik"><b>${gpuAdi}</b><span>${butce} MB kullanılabilir</span></div>`);
  parcalar.push(`<div class="plan-cubuk" title="${tepe} / ${butce} MB"><i style="width:${oran}%"></i></div>`);
  parcalar.push(`<div class="plan-alt"><span>${tepe} MB kullanılıyor</span><span>${p.bos_mb} MB boş</span></div>`);
  const llm = p.llm || {};
  parcalar.push(`<div class="plan-satir plan-llm"><span>Dil modeli</span><b>${CIHAZ_ADI[llm.cihaz] || "?"}</b><em>${llm.ad || ""} · ${llm.ctx || ""} bağlam</em></div>`);
  for (const [tip, adi] of Object.entries(BILESEN_TIPI)) {
    const k = (p.bilesenler || {})[tip];
    if (!k) continue;
    const sure = k.kazanc_sn !== undefined ? ` · ${Number(k.kazanc_sn).toFixed(2)} sn kazanç` : "";
    parcalar.push(`<div class="plan-satir"><span>${adi}</span><b>${CIHAZ_ADI[k.cihaz] || k.cihaz || "?"}</b><em>${k.anahtar || ""}${sure}</em></div>`);
  }
  if ((p.uyarilar || []).length) {
    parcalar.push('<ul class="plan-uyari">' + p.uyarilar.map((u) => `<li>${u}</li>`).join("") + "</ul>");
  }
  el.innerHTML = parcalar.join("");
}

async function planYukle() {
  try {
    durum.plan = await api("/api/plan");
    planCiz();
    llmAlaniniGoster();
  } catch (h) { /* plan gelmezse kart boş kalır */ }
}

$("#planYenileBtn").addEventListener("click", planYukle);
form.llm_motor.addEventListener("change", llmAlaniniGoster);
if (form.llm_secili) form.llm_secili.addEventListener("change", llmAlaniniGoster);

/* ---------- hazır kombinasyonlar ve benchmark sekmesi */
async function presetUygula(tur) {
  try {
    const r = await api(`/api/preset/${tur}`, { govde: {} });
    durum.ayarlar = r.ayarlar;
    if (form.llm_secili) form.llm_secili.value = r.ayarlar.llm_secili;
    form.llm_motor.value = r.ayarlar.llm_motor;
    form.llm_baglam.value = r.ayarlar.llm_baglam;
    form.llm_kv_tipi.value = r.ayarlar.llm_kv_tipi;
    form.bilgi_modeli.value = r.ayarlar.bilgi_modeli;
    form.stt_motor.value = r.ayarlar.stt_motor;
    form.tts_motoru.value = r.ayarlar.tts_motoru;
    form.bilgi_kullan.checked = !!r.ayarlar.bilgi_kullan;
    bildir(`${r.ad} uygulandı.`, "bilgi", 3500);
    setTimeout(planYukle, 400);
  } catch (h) {
    bildir("Kombinasyon uygulanamadı: " + h.message, "hata");
  }
}

$("#presetEnIyiBtn")?.addEventListener("click", () => presetUygula("en_iyi"));
$("#presetTubitakBtn")?.addEventListener("click", () => presetUygula("tubitak"));

function _barSatir(etiket, degerMetni, yuzde, renk = "", meta = "") {
  const w = Math.max(2, Math.min(100, Math.round(yuzde)));
  return `<div class="bench-satir">
    <div class="bench-etiket"><span>${etiket}</span><span>${degerMetni}</span></div>
    <div class="bench-iz"><i class="bench-bar ${renk}" style="width:${w}%"></i></div>
    ${meta ? `<div class="bench-meta">${meta}</div>` : ""}
  </div>`;
}

function benchCiz(veri) {
  const el = $("#benchGovde");
  if (!el) return;
  const b = veri.bilge || {};
  const o = veri.olcum || {};
  const parcalar = [];

  // En iyi kombinasyon kartı
  parcalar.push(`<div class="bench-oneri">
    <h3>Önerilen: En İyi Seçenek (Hızlı + Türkçe RAG)</h3>
    <p><b>Qwen3.5-4B Q4_K_M</b> (GPU 8K q8_0 · 0.53 sn TTFT, ~20.8 tok/s) + <b>Bilge-embedding-1B Q8_0</b> (TÜBİTAK · +0.366 gürültü ayrımı) + <b>Türkçe STT 66M</b> (CPU 1.02 sn) + <b>Piper</b> (CPU 1.30 sn).</p>
    <div class="preset-bar">
      <button type="button" class="birincil-btn" id="benchEnIyiBtn">En iyi seçeneği uygula</button>
      <button type="button" class="ikincil-btn" id="benchTubitakBtn">Tam TÜBİTAK (Bilge)</button>
    </div>
  </div>`);

  // LLM karşılaştırma
  const llmler = { ...(b.llm_qwen || {}), ...(b.llm_bilge || {}) };
  const llmKayit = Object.entries(llmler).filter(([, v]) => v && !v.hata);
  if (llmKayit.length) {
    const maxTps = Math.max(...llmKayit.map(([, v]) => Number(v.ort_tps || 0)), 1);
    const maxTtft = Math.max(...llmKayit.map(([, v]) => Number(v.ort_ttft_sn || 0)), 0.1);
    const maxVram = Math.max(...llmKayit.map(([, v]) => Number(v.vram_delta_mb || 0)), 1);

    parcalar.push(`<div class="bench-kart">
      <h3>Dil Modelleri — Üretim Hızı (token/sn)</h3>
      <p class="bench-not">Yüksek değer daha hızlı yanıt demektir.</p>
      ${llmKayit.map(([ad, v]) => {
        const renk = ad.includes("Qwen") ? "yesil" : "mor";
        const meta = `VRAM artış: +${v.vram_delta_mb} MB · Yükleme: ${v.yukleme_sn} sn`;
        return _barSatir(ad, `${Number(v.ort_tps).toFixed(1)} tok/s`, (v.ort_tps / maxTps) * 100, renk, meta);
      }).join("")}
    </div>`);

    parcalar.push(`<div class="bench-izgara">
      <div class="bench-kart">
        <h3>İlk Token Gecikmesi (TTFT)</h3>
        <p class="bench-not">Düşük değer daha çabuk başlangıç demektir.</p>
        ${llmKayit.map(([ad, v]) => {
          const renk = v.ort_ttft_sn < 1.0 ? "yesil" : (v.ort_ttft_sn < 1.5 ? "sari" : "pembe");
          return _barSatir(ad.replace("Bilge-9B-Talimat", "Bilge-9B"), `${Number(v.ort_ttft_sn).toFixed(2)} sn`, (v.ort_ttft_sn / maxTtft) * 100, renk);
        }).join("")}
      </div>
      <div class="bench-kart">
        <h3>Ekran Kartı Bellek Artışı (VRAM)</h3>
        <p class="bench-not">RTX 3050 6 GB üzerinde ölçülen net artış.</p>
        ${llmKayit.map(([ad, v]) => {
          return _barSatir(ad.replace("Bilge-9B-Talimat", "Bilge-9B"), `+${v.vram_delta_mb} MB`, (v.vram_delta_mb / maxVram) * 100, v.vram_delta_mb > 3100 ? "pembe" : "");
        }).join("")}
      </div>
    </div>`);
  }

  // Embedding karşılaştırma
  const gom = b.gomme || {};
  const gomKayit = Object.entries(gom).filter(([, v]) => v && !v.hata);
  if (gomKayit.length) {
    const maxAyirim = Math.max(...gomKayit.map(([, v]) => Number(v.ayirim || 0)), 0.1);
    const maxIdx = Math.max(...gomKayit.map(([, v]) => Number(v.indeks_sn || 0)), 1);
    const maxSorgu = Math.max(...gomKayit.map(([, v]) => Number(v.sorgu_ms || 0)), 1);
    parcalar.push(`<div class="bench-izgara">
      <div class="bench-kart">
        <h3>Bilgi Bankası — Gürültü Ayrımı</h3>
        <p class="bench-not">İlgili soru ile alakasız sohbet arasındaki fark (yüksek = daha iyi).</p>
        ${gomKayit.map(([ad, v]) => {
          const renk = ad.includes("bilge") ? "yesil" : "";
          const meta = `R@1: ${(v.recall_1 * 100).toFixed(0)}% · R@3: ${(v.recall_3 * 100).toFixed(0)}% · MRR: ${v.mrr}`;
          return _barSatir(ad, `+${Number(v.ayirim).toFixed(3)}`, (v.ayirim / maxAyirim) * 100, renk, meta);
        }).join("")}
      </div>
      <div class="bench-kart">
        <h3>90 Madde İndeksleme Süresi</h3>
        <p class="bench-not">Bilgi bankasını sıfırdan vektörleştirme (düşük = daha hızlı).</p>
        ${gomKayit.map(([ad, v]) => {
          const renk = v.indeks_sn < 10 ? "yesil" : (v.indeks_sn < 100 ? "sari" : "pembe");
          return _barSatir(ad, `${Number(v.indeks_sn).toFixed(2)} sn`, (v.indeks_sn / maxIdx) * 100, renk, `Boyut: ${v.boyut} · Sorgu: ${Number(v.sorgu_ms).toFixed(0)} ms`);
        }).join("")}
      </div>
    </div>`);
    parcalar.push(`<div class="bench-kart">
      <h3>Anlamsal Sorgu Gecikmesi (ms)</h3>
      <p class="bench-not">Her soruda geçen arama süresi (düşük = daha hızlı).</p>
      ${gomKayit.map(([ad, v]) => _barSatir(ad, `${Number(v.sorgu_ms).toFixed(0)} ms`, (v.sorgu_ms / maxSorgu) * 100, v.sorgu_ms < 500 ? "yesil" : "sari")).join("")}
    </div>`);
  }

  // STT / TTS karşılaştırma
  const sesSatirlar = [];
  if (o.stt) {
    if (o.stt["whisper-large-v3-turbo"]) {
      const w = o.stt["whisper-large-v3-turbo"];
      if (w.cpu_sn) sesSatirlar.push(["Whisper large-v3-turbo (CPU)", w.cpu_sn, "pembe"]);
      if (w.gpu_sn) sesSatirlar.push(["Whisper large-v3-turbo (GPU)", w.gpu_sn, "yesil"]);
    }
    if (o.stt["turkish-stt-66m"]?.cpu_sn) sesSatirlar.push(["Türkçe STT 66M (CPU, 0 MB VRAM)", o.stt["turkish-stt-66m"].cpu_sn, "yesil"]);
  }
  if (o.tts) {
    if (o.tts.piper?.cpu_sn) sesSatirlar.push(["Piper fettah-medium (CPU)", o.tts.piper.cpu_sn, ""]);
    if (o.tts.ema?.cpu_sn) sesSatirlar.push(["EMA Lightning (CPU)", o.tts.ema.cpu_sn, "mor"]);
  }
  if (sesSatirlar.length) {
    const maxS = Math.max(...sesSatirlar.map((s) => s[1]), 0.1);
    parcalar.push(`<div class="bench-kart">
      <h3>Ses Tanıma ve Seslendirme Süreleri</h3>
      <p class="bench-not">Düşük değer daha hızlı tepki demektir (olcum.json).</p>
      ${sesSatirlar.map(([ad, sn, renk]) => _barSatir(ad, `${Number(sn).toFixed(2)} sn`, (sn / maxS) * 100, renk)).join("")}
    </div>`);
  }

  if (parcalar.length === 1) {
    parcalar.push('<p class="plan-bos">Henüz kayıtlı benchmark verisi bulunamadı.</p>');
  }
  el.innerHTML = parcalar.join("");
  $("#benchEnIyiBtn")?.addEventListener("click", () => presetUygula("en_iyi"));
  $("#benchTubitakBtn")?.addEventListener("click", () => presetUygula("tubitak"));
}

async function benchAc() {
  panelAc("benchPerde", true);
  try {
    const veri = await api("/api/benchmark");
    benchCiz(veri);
  } catch (h) {
    $("#benchGovde").innerHTML = `<p class="plan-bos">Benchmark verisi alınamadı: ${h.message}</p>`;
  }
}

$("#benchBtn")?.addEventListener("click", benchAc);

function sesAyarlari() {
  const v = { tts_motoru: form.tts_motoru.value, evren_ses: form.evren_ses.value };
  const anahtar = form.evren_anahtar.value.trim();
  if (anahtar) v.evren_anahtar = anahtar;
  return v;
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const veri = {
    asistan_adi: form.asistan_adi.value.trim() || "Asistan",
    kullanici_adi: form.kullanici_adi.value.trim(),
    sessizlik_sn: Number(form.sessizlik_sn.value),
    vad_esik: Number(form.vad_esik.value),
    konusma_hizi: Number(form.konusma_hizi.value),
    sesli_cevap: form.sesli_cevap.checked,
    cevap_uzunlugu: form.cevap_uzunlugu.value,
    llm_model: form.llm_model.value.trim() || "gemma3:4b",
    llm_motor: form.llm_motor.value,
    llm_secili: form.llm_secili ? form.llm_secili.value : "Qwen3.5-4B-Q4_K_M.gguf",
    llm_baglam: Number(form.llm_baglam.value),
    llm_kv_tipi: form.llm_kv_tipi.value,
    stt_motor: form.stt_motor.value,
    bilgi_modeli: form.bilgi_modeli.value,
    whisper_cihaz: form.whisper_cihaz.value,
    whisper_model: form.whisper_model.value,
    bilgi_kullan: form.bilgi_kullan.checked,
    mikrofon: form.mikrofon.value === "" ? null : Number(form.mikrofon.value),
    hoparlor: form.hoparlor.value === "" ? null : Number(form.hoparlor.value),
    ...sesAyarlari(),
  };
  try {
    const r = await api("/api/ayarlar", { govde: veri });
    durum.ayarlar = r.ayarlar;
    adGoster();
    panelAc("ayarPerde", false);
    form.evren_anahtar.value = "";
    if (veri.tts_motoru === "evren" && !r.ayarlar.evren_anahtar_var) {
      bildir("EVREN için API anahtarı gerekli. Anahtar girilene kadar Piper sesi kullanılacak.", "hata", 6000);
    } else if (veri.evren_anahtar && !r.degisen.includes("evren_anahtar") && !r.ayarlar.evren_anahtar_var) {
      bildir("API anahtarı kaydedilemedi: boşluk içermemeli.", "hata", 5000);
    } else {
      bildir(r.degisen.length ? "Ayarlar kaydedildi." : "Değişiklik yok.", "bilgi", 2000);
    }
  } catch (h) { bildir("Kaydedilemedi: " + h.message, "hata"); }
});

$("#sesTestBtn").addEventListener("click", async () => {
  // Önce seçili hoparlör ve hız kaydedilsin ki deneme onunla çalsın
  try {
    const r = await api("/api/ayarlar", { govde: {
      hoparlor: form.hoparlor.value === "" ? null : Number(form.hoparlor.value),
      konusma_hizi: Number(form.konusma_hizi.value),
      ...sesAyarlari(),
    } });
    durum.ayarlar = r.ayarlar;
    form.evren_anahtar.value = "";
    evrenAlaniniGoster();
    await api("/api/ses_test", { govde: {} });
  } catch (h) { bildir(h.message, "hata"); }
});

/* ============================================================== Başla */
durumGoster("hazir", false);
baglan();
