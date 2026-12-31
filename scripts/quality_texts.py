"""Texts for quality.py to say, how they are read out, and how two transcripts are compared."""
import random, re, unicodedata

SPOKEN = ("en", "es", "fr", "it", "de", "pt", "ru", "ja", "ko", "zh")
DENSE = ("zh", "yue", "ja", "th", "ko")  # compared by characters: words aren't set apart, or not the same way by everyone
PLAIN = 170  # sentences of FLEURS for each language

# Words for symbols, by language: point, percent, currency (one, many, small part), at, dot, slash, and what stands between units and cents.
SIGNS = {
    "en": dict(point="point", percent="percent", eur=("euro", "euros", "cents"), usd=("dollar", "dollars", "cents"), gbp=("pound", "pounds", "pence"), join="and", at="at", dot="dot", slash="slash", minus="minus", and_="and"),
    "es": dict(point="coma", percent="por ciento", eur=("euro", "euros", "céntimos"), usd=("dólar", "dólares", "centavos"), gbp=("libra", "libras", "peniques"), join="con", at="arroba", dot="punto", slash="barra", minus="menos", and_="y"),
    "fr": dict(point="virgule", percent="pour cent", eur=("euro", "euros", ""), usd=("dollar", "dollars", ""), gbp=("livre", "livres", ""), join="", at="arobase", dot="point", slash="slash", minus="moins", and_="et"),
    "it": dict(point="virgola", percent="per cento", eur=("euro", "euro", "centesimi"), usd=("dollaro", "dollari", "centesimi"), gbp=("sterlina", "sterline", "penny"), join="e", at="chiocciola", dot="punto", slash="barra", minus="meno", and_="e"),
    "de": dict(point="komma", percent="prozent", eur=("euro", "euro", ""), usd=("dollar", "dollar", ""), gbp=("pfund", "pfund", ""), join="", at="at", dot="punkt", slash="slash", minus="minus", and_="und"),
    "pt": dict(point="vírgula", percent="por cento", eur=("euro", "euros", "centavos"), usd=("dólar", "dólares", "centavos"), gbp=("libra", "libras", "pence"), brl=("real", "reais", "centavos"), join="e", at="arroba", dot="ponto", slash="barra", minus="menos", and_="e"),
    "ru": dict(point="целых", percent="процентов", eur=("евро", "евро", ""), usd=("доллар", "долларов", ""), gbp=("фунт", "фунтов", ""), join="", at="собака", dot="точка", slash="слэш", minus="минус", and_="и"),
}
TITLES = {"en": {"mr": "mister", "mrs": "missus", "dr": "doctor", "vs": "versus", "etc": "et cetera", "st": "saint", "ok": "okay", "km": "kilometers", "kg": "kilograms", "cm": "centimeters", "mph": "miles per hour", "a.m": "am", "p.m": "pm"},
          "es": {"sr": "señor", "sra": "señora", "dr": "doctor", "dra": "doctora", "km": "kilómetros", "kg": "kilos", "kilogramos": "kilos", "etc": "etcétera"},
          "fr": {"mme": "madame", "dr": "docteur", "km": "kilomètres", "kg": "kilos", "kilogrammes": "kilos", "etc": "et cetera"},
          "it": {"sig": "signor", "dott": "dottor", "km": "chilometri", "kg": "chili", "chilogrammi": "chili", "ecc": "eccetera"},
          "de": {"dr": "doktor", "km": "kilometer", "kg": "kilogramm", "usw": "und so weiter", "nr": "nummer", "kilo": "kilogramm"},
          "pt": {"sr": "senhor", "sra": "senhora", "dr": "doutor", "dra": "doutora", "km": "quilômetros", "kg": "quilos", "quilogramas": "quilos", "etc": "etcétera"}}


def cardinal(n, lang):
    if lang in ("zh", "yue"):
        return chinese(n)
    from num2words import num2words
    try:
        return num2words(n, lang="pt_BR" if lang == "pt" else lang)
    except NotImplementedError:
        return str(n)


def chinese(n):
    if n < 0: return "负" + chinese(-n)
    if n < 10: return "零一二三四五六七八九"[n]
    for unit, name in ((10 ** 8, "亿"), (10 ** 4, "万"), (1000, "千"), (100, "百"), (10, "十")):
        if n >= unit:
            head, rest = divmod(n, unit)
            return ("" if unit == 10 and head == 1 else chinese(head)) + name + (("零" if rest < unit // 10 else "") + chinese(rest) if rest else "")


def digits(s, lang):
    return " ".join(cardinal(int(c), lang) for c in s)


def number(s, lang, style):
    """How the digits `s` are read: as a number, like a year, or one by one."""
    if style == 2 or (s.startswith("0") and len(s) > 1):
        return digits(s, lang)
    n = int(s)
    if style == 1 and lang in ("en", "de") and 1100 <= n <= 2099 and not 2000 <= n < 2010:
        if lang == "de":
            return cardinal(n // 100, lang) + "hundert" + (cardinal(n % 100, lang) if n % 100 else "")
        return cardinal(n // 100, lang) + " " + ("hundred" if n % 100 == 0 else "oh " + cardinal(n % 100, lang) if n % 100 < 10 else cardinal(n % 100, lang))
    return cardinal(n, lang)


def written_out(t, lang, style):
    """`t` with its digits and symbols in words."""
    w = SIGNS.get(lang)
    if w:
        marks = {"$": "usd", "€": "eur", "£": "gbp"}
        if "brl" in w:
            t = t.replace("R$", "₢"); marks["₢"] = "brl"
        num = r"\d{1,3}(?:[.,  ]\d{3})+(?:[.,]\d{1,2})?(?!\d)|\d+(?:[.,]\d+)?"

        def money(sign, amount):
            one, many, small = w[marks[sign]]
            whole, part = split(amount)
            if part is None or len(part) != 2: return f" {amount} {many} "
            return f" {whole} {one if whole == '1' else many} " + (f"{w['join']} {int(part)} {small} " if int(part) else "")
        t = re.sub(rf"([$€£₢])\s?({num})", lambda m: money(m[1], m[2]), t)
        t = re.sub(rf"({num})\s?([$€£₢])", lambda m: money(m[2], m[1]), t)
        t = t.replace("%", f" {w['percent']} ").replace("&", f" {w['and_']} ").replace("°C", " degrees celsius " if lang == "en" else " grados ")
        t = re.sub(r"(?<=\S)@(?=\S)", f" {w['at']} ", t)
        t = re.sub(r"(?<=[^\W\d])\.(?=[^\W\d]{2})", f" {w['dot']} ", t)
        t = re.sub(r"(?<=[^\W\d])/(?=[^\W\d])", f" {w['slash']} ", t)
        t = re.sub(r"\b(\d{1,2})[:h](\d\d)\b", lambda m: f"{m[1]} {'' if m[2] == '00' else ('oh ' if lang == 'en' and m[2][0] == '0' else '') + str(int(m[2]))} ", t)
        t = re.sub(num, lambda m: " " + number_words(m[0], lang, style) + " ", t)
    return re.sub(r"\d+", lambda m: f" {number(m[0], lang, style)} " if lang not in DENSE else number(m[0], lang, style), t)


def split(amount):
    """The digits before and after the decimal mark. Three digits after a mark are thousands."""
    m = re.fullmatch(r"(.*)[.,](\d{1,2}|\d{4,})", amount)
    whole, part = (m[1], m[2]) if m else (amount, None)
    return re.sub(r"\D", "", whole), part


def number_words(s, lang, style):
    whole, part = split(s)
    out = number(whole, lang, style if s.isdigit() else 0)
    if part is None: return out
    return f"{out} {SIGNS[lang]['point']} {digits(part, lang) if lang == 'en' or style == 2 or part[0] == '0' else number(part, lang, 0)}"


def readings(text, lang):
    """The ways a transcript can be meant, each a list of words, or of characters for scripts without spaces."""
    text = unicodedata.normalize("NFKC", text).replace("’", "'").replace("­", "")
    if lang == "en":  # 21st and 3rd as words
        from num2words import num2words
        text = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", lambda m: num2words(int(m[1]), to="ordinal"), text)
        text = re.sub(r"\b(\d)0s\b", lambda m: {"2": "twenties", "6": "sixties", "7": "seventies", "8": "eighties", "9": "nineties"}.get(m[1], m[0]), text)
    out = []
    for style in (0, 1, 2) if re.search(r"\d", text) else (0,):
        t = written_out(text, lang, style).casefold()
        t = "".join(c if unicodedata.category(c)[0] in "LNM" or c == "'" else " " for c in t).replace("'", "" if lang == "en" else " ")
        if lang in DENSE:
            words = [c for c in t if not c.isspace()]
        else:
            names = TITLES.get(lang, {})
            words = " ".join(names.get(x, x) for x in t.split()).split()
        if words not in out:
            out.append(words)
    return out


def as_asked(heard, text):
    """Recognizers write 7.20 for 7:20 and 5 euros for 5 €. That is right if the text has it the other way."""
    for a, b in re.findall(r"\b(\d\d?):(\d\d)\b", text):
        heard = re.sub(rf"\b{a}\.{b}(?!\d)", f"{a}:{b}", heard)
    heard = re.sub(r"(\d) ?([ap])\.? ?m\b\.?", r"\1 \2.m.", heard) if re.search(r"\d [ap]\.m\.", text) else heard
    return re.sub(r"(\d) euros?\b", r"\1 €", heard, flags=re.I) if "€" in text else heard


def join_words(a, b):
    """Writes compounds in both the way the one who joins them does: `web site` and `website` are the same."""
    def joined(x, y):
        seen, out, i = set(y) - set(x), [], 0
        while i < len(x):
            for k in (4, 3, 2):
                if i + k <= len(x) and "".join(x[i:i + k]) in seen:
                    out.append("".join(x[i:i + k]))
                    i += k
                    break
            else:
                out.append(x[i])
                i += 1
        return out
    a2 = joined(a, b)
    return a2, joined(b, a2)


# ---- the texts ----

NAMES = {
    "en": ["Siobhan Gallagher", "Rajesh Krishnamurthy", "Giuseppe Bianchi", "Margaret O'Neill", "Wolfgang Schneider", "Chloe Beauchamp", "Hiroshi Tanaka", "Olumide Adeyemi", "Zoe Castellanos", "Mikhail Petrov"],
    "es": ["Guadalupe Hernández", "Joaquín Ibáñez", "Begoña Echeverría", "Íñigo Zubizarreta", "Ximena Quiroga"],
    "fr": ["Françoise Lefèvre", "Guillaume Dubois", "Anaïs Rousseau", "Benoît Chevalier", "Hélène Moreau"],
    "it": ["Giuseppe Bianchi", "Chiara Esposito", "Niccolò Guicciardini", "Ginevra Colombo", "Matteo Sciacca"],
    "de": ["Jürgen Schäfer", "Katharina Weiß", "Björn Müller", "Annegret Köhler", "Matthias Schröder"],
    "pt": ["João Guimarães", "Conceição Magalhães", "Thiago Nóbrega", "Letícia Araújo", "Caetano Brandão"],
}
MONTHS = {
    "en": "January February March April May June July August September October November December".split(),
    "es": "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre".split(),
    "fr": "janvier février mars avril mai juin juillet août septembre octobre novembre décembre".split(),
    "it": "gennaio febbraio marzo aprile maggio giugno luglio agosto settembre ottobre novembre dicembre".split(),
    "de": "Januar Februar März April Mai Juni Juli August September Oktober November Dezember".split(),
    "pt": "janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro".split(),
}
WORD = {
    "en": "Yes. No. Okay. Stop! Hello. Thanks. Why? Sorry. Seven. Done.".split(), "es": "Sí. No. Vale. ¡Hola! Gracias. ¿Cuándo? Siete. Listo.".split(),
    "fr": "Oui. Non. Merci. Bonjour ! Pourquoi ? Sept. Voilà.".replace(" !", "!").replace(" ?", "?").split(), "it": "Sì. No. Grazie. Ciao! Perché? Sette. Fatto.".split(),
    "de": "Ja. Nein. Danke. Hallo! Warum? Sieben. Fertig.".split(), "pt": "Sim. Não. Obrigado. Olá! Quando? Sete. Pronto.".split(),
    "ru": "Да. Нет. Спасибо. Привет! Почему? Семь. Готово.".split(), "ja": ["はい。", "いいえ。", "ありがとう。", "こんにちは。", "なぜ？", "わかりました。"],
    "ko": ["네.", "아니요.", "감사합니다.", "안녕하세요!", "왜요?", "알겠습니다."], "zh": ["是的。", "不是。", "谢谢。", "你好！", "为什么？", "好了。"],
}
# Frames with a slot: number, money, decimal, percent, time, date, year, and units.
FRAMES = {
    "en": dict(number=["There were {} people in the hall.", "We counted {} boxes this morning.", "She has read {} pages so far."], money=["The repair costs {} in total.", "He paid {} for the old lamp."],
               decimal=["The sample measured {} on the scale.", "The average rose to {} last year."], percent=["About {} of the visitors came back.", "Sales fell by {} in the spring."],
               time=["The train leaves at {}.", "Please call me back at {}."], date=["The contract starts on {}.", "Her birthday is {}."], year=["The bridge was built in {}.", "They moved here in {}."],
               unit=[("The trail is {} km long.", "The trail is {} kilometers long."), ("The parcel weighs {} kg.", "The parcel weighs {} kilograms."), ("He was driving {} mph.", "He was driving {} miles per hour.")]),
    "es": dict(number=["Había {} personas en la sala.", "Contamos {} cajas esta mañana."], money=["La reparación cuesta {} en total.", "Pagó {} por la lámpara."],
               decimal=["La media subió a {} el año pasado."], percent=["El {} de los visitantes volvió."], time=["El tren sale a las {}."], date=["El contrato empieza el {}."], year=["El puente se construyó en {}."],
               unit=[("El sendero tiene {} km de largo.", "El sendero tiene {} kilómetros de largo."), ("El paquete pesa {} kg.", "El paquete pesa {} kilos.")]),
    "fr": dict(number=["Il y avait {} personnes dans la salle.", "Nous avons compté {} boîtes ce matin."], money=["La réparation coûte {} au total."], decimal=["La moyenne est montée à {} l'an dernier."],
               percent=["Environ {} des visiteurs sont revenus."], time=["Le train part à {}."], date=["Le contrat commence le {}."], year=["Le pont a été construit en {}."],
               unit=[("Le sentier fait {} km de long.", "Le sentier fait {} kilomètres de long."), ("Le colis pèse {} kg.", "Le colis pèse {} kilos.")]),
    "it": dict(number=["C'erano {} persone nella sala.", "Abbiamo contato {} scatole stamattina."], money=["La riparazione costa {} in totale."], decimal=["La media è salita a {} l'anno scorso."],
               percent=["Circa il {} dei visitatori è tornato."], time=["Il treno parte alle {}."], date=["Il contratto inizia il {}."], year=["Il ponte fu costruito nel {}."],
               unit=[("Il sentiero è lungo {} km.", "Il sentiero è lungo {} chilometri."), ("Il pacco pesa {} kg.", "Il pacco pesa {} chili.")]),
    "de": dict(number=["Es waren {} Leute im Saal.", "Wir haben heute {} Kisten gezählt."], money=["Die Reparatur kostet insgesamt {}."], decimal=["Der Durchschnitt stieg auf {}."],
               percent=["Etwa {} der Besucher kamen zurück."], time=["Der Zug fährt um {} Uhr."], date=["Der Vertrag beginnt am {}."], year=["Die Brücke wurde {} gebaut."],
               unit=[("Der Weg ist {} km lang.", "Der Weg ist {} Kilometer lang."), ("Das Paket wiegt {} kg.", "Das Paket wiegt {} Kilogramm.")]),
    "pt": dict(number=["Havia {} pessoas na sala.", "Contamos {} caixas hoje de manhã."], money=["O conserto custa {} no total."], decimal=["A média subiu para {} no ano passado."],
               percent=["Cerca de {} dos visitantes voltaram."], time=["O trem sai às {}."], date=["O contrato começa em {}."], year=["A ponte foi construída em {}."],
               unit=[("A trilha tem {} km de extensão.", "A trilha tem {} quilômetros de extensão."), ("O pacote pesa {} kg.", "O pacote pesa {} quilos.")]),
    "ru": dict(number=["В этом году приехали {} туристов."], year=["Мост построили в {} году."]), "ja": dict(number=["会場には{}人がいました。"], year=["この橋は{}年に建てられました。"]),
    "ko": dict(number=["오늘 상자 {}개를 옮겼습니다."], year=["이 다리는 {}년에 지어졌습니다."]), "zh": dict(number=["会场里有{}个人。"], year=["这座桥建于{}年。"]),
}
OTHER = {  # kind, as written, as read
    "en": [("short", "Dr. Adams met Mr. and Mrs. Green vs. the city council.", "Doctor Adams met Mister and Missus Green versus the city council."), ("short", "Bring pens, paper, etc. to the meeting.", "Bring pens, paper, et cetera to the meeting."),
           ("short", "The U.S. team meets at 9 a.m. on Mon. morning.", "The US team meets at nine AM on Monday morning."), ("short", "See fig. 4 on p. 12 for details.", "See figure four on page twelve for details."), ("short", "The CEO of the BBC spoke with NASA about AI.", "The CEO of the BBC spoke with NASA about AI."),
           ("short", "Turn left on Main St. and then right on Park Ave.", "Turn left on Main Street and then right on Park Avenue."), ("short", "Use e.g. butter or oil, i.e. some fat.", ["Use for example butter or oil, that is some fat.", "Use e g butter or oil, i e some fat."]),
           ("list", "Shopping list:\n- two apples\n- a loaf of bread\n- some cheese\n- washing powder", None), ("list", "1. Open the lid.\n2. Pour in the water.\n3. Press the green button.", "One. Open the lid. Two. Pour in the water. Three. Press the green button."),
           ("list", "Today:\n* call the bank\n* water the plants\n* pick up the children", None), ("emoji", "Great job! 🎉 See you tomorrow 😊", "Great job! See you tomorrow"), ("emoji", "I love this ❤️ so much 😂😂😂", "I love this so much"), ("emoji", "👍 Sounds good to me.", "Sounds good to me."),
           ("capitals", "THE MEETING HAS BEEN MOVED TO THE SECOND FLOOR.", None), ("capitals", "PLEASE DO NOT LEAVE YOUR BAGS UNATTENDED.", None), ("capitals", "WARNING! THE FLOOR IS VERY WET TODAY.", None),
           ("quote", "\"I never said that,\" she whispered, \"and you know it.\"", None), ("quote", "He called it ‘a very good year’ and smiled.", None), ("quote", "Then he asked: “Where did everybody go?”", None),
           ("mail", "Write to john.smith@example.com for help.", "Write to john dot smith at example dot com for help."), ("mail", "My address is anna_lee42@mail.org.", ["My address is anna lee forty two at mail dot org.", "My address is anna underscore lee forty two at mail dot org.", "My address is anna underscore lee four two at mail dot org."]),
           ("link", "Visit www.example.com/help today.", ["Visit w w w dot example dot com slash help today.", "Visit www dot example dot com slash help today."]), ("link", "The page is https://news.example.org for now.", ["The page is news dot example dot org for now.", "The page is h t t p s colon slash slash news dot example dot org for now."]),
           ("mark", "It's 5 o'clock & we're 100% ready.", "It's five o'clock and we're one hundred percent ready."), ("mark", "The temperature was -5 °C at noon.", "The temperature was minus five degrees celsius at noon."), ("mark", "Call 555-0199 before noon.", "Call five five five oh one nine nine before noon."),
           ("mark", "She came 1st, he came 3rd, and I came 21st.", "She came first, he came third, and I came twenty first."), ("mark", "Add 1/2 cup of milk and 3/4 cup of sugar.", ["Add half a cup of milk and three quarters of a cup of sugar.", "Add one half cup of milk and three quarters cup of sugar.", "Add one half cup of milk and three fourths cup of sugar."]),
           ("mark", "The film won 4–2 in the 1990s.", ["The film won four to two in the nineteen nineties.", "The film won four two in the nineteen nineties."]), ("mark", "Wait... what?!", None), ("mark", "Well — I suppose so; let's go (quickly).", None)],
    "es": [("short", "El Sr. López habló con la Dra. Ruiz.", "El señor López habló con la doctora Ruiz."), ("short", "Traiga papel, lápices, etc.", "Traiga papel, lápices, etcétera."), ("list", "Lista:\n- dos manzanas\n- un poco de queso\n- pan", None), ("emoji", "¡Muy bien! 🎉 Hasta mañana 😊", "¡Muy bien! Hasta mañana"),
           ("capitals", "LA REUNIÓN SE HA CAMBIADO AL SEGUNDO PISO.", None), ("quote", "«No lo sé», dijo ella, «pero me gusta».", None), ("mail", "Escriba a ana@ejemplo.com hoy.", "Escriba a ana arroba ejemplo punto com hoy."), ("mark", "Hace -5 °C esta mañana.", ["Hace menos cinco grados esta mañana.", "Hace menos cinco grados celsius esta mañana."])],
    "fr": [("short", "Mme Durand a vu le Dr Petit.", "Madame Durand a vu le docteur Petit."), ("short", "Apportez du papier, des stylos, etc.", "Apportez du papier, des stylos, et cetera."), ("list", "Liste :\n- deux pommes\n- un peu de fromage\n- du pain", None), ("emoji", "Très bien ! 🎉 À demain 😊", "Très bien ! À demain"),
           ("capitals", "LA RÉUNION A ÉTÉ DÉPLACÉE AU DEUXIÈME ÉTAGE.", None), ("quote", "« Je ne sais pas », dit-elle, « mais j'aime ça ».", None), ("mail", "Écrivez à anne@exemple.fr aujourd'hui.", "Écrivez à anne arobase exemple point fr aujourd'hui."), ("mark", "Il fait -5 °C ce matin.", ["Il fait moins cinq degrés ce matin.", "Il fait moins cinq degrés celsius ce matin."])],
    "it": [("short", "Il Sig. Rossi ha visto il Dott. Verdi.", "Il signor Rossi ha visto il dottor Verdi."), ("short", "Porta carta, penne, ecc.", "Porta carta, penne, eccetera."), ("list", "Lista:\n- due mele\n- un po' di formaggio\n- il pane", None), ("emoji", "Molto bene! 🎉 A domani 😊", "Molto bene! A domani"),
           ("capitals", "LA RIUNIONE È STATA SPOSTATA AL SECONDO PIANO.", None), ("quote", "«Non lo so», disse lei, «ma mi piace».", None), ("mail", "Scrivi a anna@esempio.it oggi.", "Scrivi a anna chiocciola esempio punto it oggi."), ("mark", "Stamattina ci sono -5 °C.", ["Stamattina ci sono meno cinque gradi.", "Stamattina ci sono meno cinque gradi celsius."])],
    "de": [("short", "Dr. Braun kennt Fr. Lange und Hr. Vogt.", "Doktor Braun kennt Frau Lange und Herr Vogt."), ("short", "Bring Papier, Stifte usw. mit.", "Bring Papier, Stifte und so weiter mit."), ("short", "Das ist z. B. sehr gut.", "Das ist zum Beispiel sehr gut."), ("list", "Liste:\n- zwei Äpfel\n- etwas Käse\n- Brot", None), ("emoji", "Sehr gut! 🎉 Bis morgen 😊", "Sehr gut! Bis morgen"),
           ("capitals", "DIE SITZUNG WURDE IN DEN ZWEITEN STOCK VERLEGT.", None), ("quote", "„Ich weiß es nicht“, sagte sie, „aber es gefällt mir.“", None), ("mail", "Schreiben Sie an anna@beispiel.de.", "Schreiben Sie an anna at beispiel punkt d e."), ("mark", "Heute Morgen sind es -5 °C.", ["Heute Morgen sind es minus fünf Grad.", "Heute Morgen sind es minus fünf Grad Celsius."])],
    "pt": [("short", "O Sr. Lima falou com a Dra. Souza.", "O senhor Lima falou com a doutora Souza."), ("short", "Traga papel, canetas, etc.", "Traga papel, canetas, etcétera."), ("list", "Lista:\n- duas maçãs\n- um pouco de queijo\n- pão", None), ("emoji", "Muito bem! 🎉 Até amanhã 😊", "Muito bem! Até amanhã"),
           ("capitals", "A REUNIÃO FOI TRANSFERIDA PARA O SEGUNDO ANDAR.", None), ("quote", "\"Não sei\", disse ela, \"mas eu gosto\".", None), ("mail", "Escreva para ana@exemplo.com hoje.", "Escreva para ana arroba exemplo ponto com hoje."), ("mark", "Faz -5 °C hoje de manhã.", ["Faz menos cinco graus hoje de manhã.", "Faz menos cinco graus celsius hoje de manhã."])],
}


def make(lang, plain):
    """The texts of one language: sentences of FLEURS, and made-up ones for all that isn't a plain word."""
    rng, rows = random.Random(f"say {lang}"), []

    def add(kind, text, spoken=None):
        rows.append(dict(id=f"{lang}/{kind}/{len(rows)}", lang=lang, kind=kind, text=text, spoken=spoken))
    rng.shuffle(plain)
    for t in plain[:PLAIN]:
        add("plain", t)
    comma = "." if lang in ("en", "ru", "ja", "ko", "zh") else ","
    group = "," if lang in ("en", "ja", "ko", "zh") else ("." if lang != "fr" else " ")
    say = lambda n: cardinal(n, lang)
    f, w = FRAMES[lang], SIGNS.get(lang)
    fill = lambda frame, a, b: (frame.format(a), [frame.format(x) for x in (b if isinstance(b, list) else [b])])
    for i in range(24):
        n = rng.choice([rng.randint(2, 20), rng.randint(21, 999), rng.randint(1000, 9999), rng.randint(10000, 999999)])
        shown = f"{n:,}".replace(",", group) if n > 9999 or (n > 999 and rng.random() < 0.5) else str(n)
        add("number", *fill(rng.choice(f["number"]), shown, say(n)))
    for i in range(12):
        n = rng.randint(1100, 1999) if rng.random() < 0.7 else rng.randint(2001, 2026)
        add("year", *fill(rng.choice(f["year"]), n, [number(str(n), lang, 1), say(n)] + ([digits(str(n), lang)] if lang == "zh" else [])))
    if w and "money" in f:
        for i in range(24):
            n, c, sign = rng.choice([rng.randint(2, 99), rng.randint(100, 9999)]), rng.choice([0, 0, rng.randint(10, 99)]), rng.choice(["usd", "eur", "gbp"] if lang == "en" else ["eur"] if lang != "pt" else ["brl"])
            mark = dict(usd="$", eur="€", gbp="£", brl="R$")[sign]
            amount = f"{n}{comma}{c:02d}" if c else str(n)
            _, many, small = w[sign]
            spoken = f"{say(n)} {many}" + (f" {w['join']} {say(c)} {small}" if c else "")
            other = f"{say(n)} {many}" + (f" {say(c)}" if c else "")
            add("money", *fill(rng.choice(f["money"]), f"{mark} {amount}" if lang == "pt" else f"{mark}{amount}" if lang == "en" else f"{amount} {mark}", [spoken, other]))
        for i in range(10):
            a, b = rng.randint(0, 99), rng.randint(1, 99)
            add("decimal", *fill(rng.choice(f["decimal"]), f"{a}{comma}{b}", [f"{say(a)} {w['point']} {digits(str(b), lang)}", f"{say(a)} {w['point']} {say(b)}"]))
        for i in range(10):
            n = rng.randint(2, 100)
            add("percent", *fill(rng.choice(f["percent"]), f"{n}%" if lang in ("en", "es", "it", "pt") else f"{n} %", f"{say(n)} {w['percent']}"))
        for i in range(14):
            h, m = rng.randint(2, 12) if lang == "en" else rng.randint(2, 23), rng.choice([0, 15, 30, 45, 5, 10, 20, 50])
            half = rng.choice([" a.m.", " p.m.", ""]) if lang == "en" else ""
            if lang == "en":
                spoken = [f"{say(h)} {('oh ' if m < 10 else '') + say(m) if m else ('' if half else 'o clock')}{half}", f"{say(h)} {('oh ' if m < 10 else '') + say(m) if m else ''}{half}", f"{say(h)} hundred"]
            elif lang == "fr":
                spoken = f"{say(h)} heures {say(m) if m else ''}"
            elif lang == "de":
                spoken = [f"{say(h)} uhr {say(m) if m else ''}"]
            else:
                y = "e" if lang == "it" else "y" if lang == "es" else "e"
                spoken = [f"{say(h)} {x} {say(m) if m else ''}" for x in (y, "", "horas e" if lang == "pt" else "horas")] + ([f"{say(h)} {y} {half_word(lang, m)}"] if m in (15, 30) else [])
                if not m: spoken += [f"{say(h)} en punto", f"{say(h)} horas"]
            shown = f"{h}h{m:02d}" if lang == "fr" else f"{h}:{m:02d}"
            text, said = fill(rng.choice(f["time"]), shown + half, spoken)
            if lang == "de": said = [x.replace(" Uhr.", ".") for x in said]
            add("time", text, said)
        for i in range(14):
            d, m, y = rng.randint(2, 28), rng.randrange(12), rng.randint(1950, 2026)
            name = MONTHS[lang][m]
            if lang == "en":
                from num2words import num2words
                o, yy = num2words(d, to="ordinal"), number(str(y), lang, 1)
                shown = rng.choice([f"{name} {d}, {y}", f"{m + 1}/{d}/{y}" if d > 12 else f"{name} {d}, {y}", f"{name} {o_mark(d)}"])
                spoken = [f"{name} {o} {yy}", f"{name} {o} {say(y)}", f"{name} {say(d)} {yy}"] if str(y) in shown else [f"{name} {o}"]
            else:
                of = {"es": " de ", "pt": " de "}.get(lang, " ")
                shown = f"{d}.{of}{name} {y}" if lang == "de" else f"{d}{of}{name}{of}{y}"
                if lang == "de":
                    from num2words import num2words
                    spoken = [f"{num2words(d, lang='de', to='ordinal')}n {name} {x}" for x in (number(str(y), lang, 1), say(y))]
                else:
                    spoken = f"{say(d)}{of}{name}{of}{say(y)}"
            add("date", *fill(rng.choice(f["date"]), shown, spoken))
        for i in range(8):
            n, (a, b) = rng.randint(2, 180), rng.choice(f["unit"])
            add("unit", a.format(n), b.format(say(n)))
        for x in NAMES[lang]:
            add("name", {"en": "My name is {}, pleased to meet you.", "es": "Me llamo {}, encantado.", "fr": "Je m'appelle {}, enchanté.", "it": "Mi chiamo {}, piacere.", "de": "Mein Name ist {}, guten Tag.", "pt": "Meu nome é {}, muito prazer."}[lang].format(x))
        for kind, a, b in OTHER[lang]:
            add(kind, a, b)
    for x in WORD[lang]:
        add("word", x)
    at, most = PLAIN, 700 if lang in DENSE else 2000
    for i in range(4):
        t = ""
        while len(t) < most:
            t += plain[at % len(plain)] + ("" if lang in ("zh", "ja") else " ")
            at += 1
        add("long", t.strip())
    return rows


def half_word(lang, m):
    return {"es": {15: "cuarto", 30: "media"}, "it": {15: "un quarto", 30: "mezza"}, "pt": {15: "quinze", 30: "meia"}}[lang][m]


def o_mark(d):
    return f"{d}{'th' if 10 < d < 14 else {1: 'st', 2: 'nd', 3: 'rd'}.get(d % 10, 'th')}"
