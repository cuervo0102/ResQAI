"""The facts of simulation/reasons.py as sentences in each language. Edit a sentence here to change its wording.

Translating them with the AI gave mistakes ("free" became "free of charge"), so the AI now only rewords these.
"""
TEXTS = {
    "en": {
        "closest": "{amb} from {home} is the fastest available choice, {min} min away.",
        "next": "The next hospital with an available ambulance, {home}, is {min} min away.",
        "arrives": "{amb} from {home} arrives in {min} min.",
        "unused": "{amb} from {home} is faster, {min} min, and is still free.",
        "kept": "{amb} was already on its way, so the new plan kept it.",
        "human": "A human may prefer it.",
        "busy": "{home} is closer, {min} min, but all its available ambulances are assigned: {sent}.",
        "sent": "{amb} to {inc} (priority {priority})",
        "swap_longer": "Exchanging ambulances with another incident would add at least {min} min of travel in total.",
        "swap_shorter": "Exchanging ambulances with {inc} would save {min} min of travel in total.",
        "detour": "Closed roads make the trip of {amb} longer: without them it would take {min} min.",
        "no_route": "No available ambulance has an open route to this incident, so human coordinators must take over.",
        "no_ambulance": "No ambulance could be given to this incident: the ambulances that can reach it are assigned to other incidents.",
        "left_out": "This incident has no ambulance although one that can reach it is still free.",
        "covered": "{k} of {n} incidents have an ambulance.",
        "total": "Total travel time is {min} min.",
        "without_route": "No open route: {ids}.",
        "without_ambulance": "No ambulance available: {ids}.",
    },
    "fr": {
        "closest": "{amb}, de {home}, est l'ambulance disponible la plus rapide : elle arrive en {min} min.",
        "next": "Le prochain hôpital avec une ambulance disponible, {home}, est à {min} min.",
        "arrives": "{amb}, de {home}, arrive en {min} min.",
        "unused": "{amb}, de {home}, est plus rapide ({min} min) et n'est affectée à aucun incident.",
        "kept": "{amb} était déjà en route, donc le nouveau plan l'a gardée.",
        "human": "Un humain peut la préférer.",
        "busy": "{home} est plus proche ({min} min), mais toutes ses ambulances disponibles sont déjà affectées : {sent}.",
        "sent": "{amb} à {inc} (priorité {priority})",
        "swap_longer": "Échanger les ambulances avec un autre incident ajouterait au moins {min} min de trajet au total.",
        "swap_shorter": "Échanger les ambulances avec {inc} ferait gagner {min} min de trajet au total.",
        "detour": "Des routes fermées allongent le trajet de {amb} : sans elles, il prendrait {min} min.",
        "no_route": "Aucune ambulance disponible n'a de route ouverte vers cet incident : des coordinateurs humains doivent prendre le relais.",
        "no_ambulance": "Aucune ambulance n'a pu être envoyée : celles qui peuvent atteindre cet incident sont affectées à d'autres.",
        "left_out": "Cet incident n'a pas d'ambulance, alors qu'une ambulance qui peut l'atteindre n'est pas affectée.",
        "covered": "{k} incidents sur {n} ont une ambulance.",
        "total": "Le temps de trajet total est de {min} min.",
        "without_route": "Aucune route ouverte : {ids}.",
        "without_ambulance": "Aucune ambulance disponible : {ids}.",
    },
    "ar": {
        "closest": "{amb} من {home} هي أسرع سيارة إسعاف متاحة، وتصل خلال {min} دقيقة.",
        "next": "المستشفى التالي الذي لديه سيارة إسعاف متاحة هو {home}، والوصول منه يستغرق {min} دقيقة.",
        "arrives": "{amb} من {home} تصل خلال {min} دقيقة.",
        "unused": "{amb} من {home} أسرع، إذ تصل خلال {min} دقيقة، ولم تُخصَّص لأي حادث.",
        "kept": "كانت {amb} في الطريق من قبل، لذلك أبقت عليها الخطة الجديدة.",
        "human": "قد يفضّلها المنسّق البشري.",
        "busy": "{home} أقرب، والوصول منه يستغرق {min} دقيقة، لكن كل سيارات الإسعاف المتاحة فيه مخصصة: {sent}.",
        "sent": "{amb} إلى {inc} (الأولوية {priority})",
        "swap_longer": "تبادل سيارات الإسعاف مع حادث آخر سيضيف {min} دقيقة على الأقل إلى مجموع وقت الطريق.",
        "swap_shorter": "تبادل سيارات الإسعاف مع {inc} سيوفّر {min} دقيقة من مجموع وقت الطريق.",
        "detour": "الطرق المغلقة تطيل رحلة {amb}، ومن دونها كانت ستستغرق {min} دقيقة.",
        "no_route": "لا توجد طريق مفتوحة لأي سيارة إسعاف متاحة نحو هذا الحادث، لذلك يجب أن يتولى الأمر منسّقون بشريون.",
        "no_ambulance": "لم تُرسل أي سيارة إسعاف إلى هذا الحادث، لأن السيارات التي يمكنها الوصول إليه مخصصة لحوادث أخرى.",
        "left_out": "ليس لهذا الحادث سيارة إسعاف، مع أن سيارة يمكنها الوصول إليه لم تُخصَّص لأي حادث.",
        "covered": "{k} من أصل {n} حوادث لديها سيارة إسعاف.",
        "total": "مجموع وقت الطريق هو {min} دقيقة.",
        "without_route": "لا توجد طريق مفتوحة: {ids}.",
        "without_ambulance": "لا توجد سيارة إسعاف متاحة: {ids}.",
    },
    "darija": {
        "closest": "{amb} من {home} هي أسرع لومبيلونس كاينة، وكتوصل ف {min} دقيقة.",
        "next": "السبيطار اللي من بعد وفيه لومبيلونس كاينة هو {home}، والطريق منو فيها {min} دقيقة.",
        "arrives": "{amb} من {home} كتوصل ف {min} دقيقة.",
        "unused": "{amb} من {home} أسرع، كتوصل ف {min} دقيقة، ومازال ما تصيفطات لحتى حادث.",
        "kept": "{amb} كانت ديجا فالطريق، داكشي علاش الخطة الجديدة خلاتها.",
        "human": "المسؤول يقدر يختارها هي.",
        "busy": "{home} أقرب، الطريق منو فيها {min} دقيقة، ولكن لومبيلونسات اللي فيه كاملين تصيفطو: {sent}.",
        "sent": "{amb} ل {inc} (الأولوية {priority})",
        "swap_longer": "إلا بدلنا لومبيلونسات مع حادث آخر، غادي تزاد على الأقل {min} دقيقة ف مجموع الطريق.",
        "swap_shorter": "إلا بدلنا لومبيلونسات مع {inc}، غادي نربحو {min} دقيقة ف مجموع الطريق.",
        "detour": "الطرقان المسدودة طولات الطريق ديال {amb}، بلا بيها كانت غادي تاخد {min} دقيقة.",
        "no_route": "حتى لومبيلونس ما عندها طريق محلولة لهاد الحادث، خاص المسؤولين يتكلفو بيه.",
        "no_ambulance": "ما تصيفطات حتى لومبيلونس لهاد الحادث، حيت اللي يقدرو يوصلو ليه مشاو لحوادث خرين.",
        "left_out": "هاد الحادث ما عندو لومبيلونس، واخا كاينة وحدة تقدر توصل ليه ومازال ما تصيفطات.",
        "covered": "{k} من {n} ديال الحوادث عندهم لومبيلونس.",
        "total": "مجموع وقت الطريق هو {min} دقيقة.",
        "without_route": "ما كايناش طريق محلولة: {ids}.",
        "without_ambulance": "ما كايناش لومبيلونس: {ids}.",
    },
}


def write(facts, language):
    """[(key, values)] -> one sentence each."""
    texts = TEXTS[language]
    out = []
    for key, values in facts:
        if "sent" in values:
            values = {**values, "sent": ", ".join(texts["sent"].format(**s) for s in values["sent"])}
        out.append(texts[key].format(**values))
    return out
