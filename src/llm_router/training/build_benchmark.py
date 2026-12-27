"""Deterministic generator for the bilingual routing benchmark.

The committed ``data/router_benchmark.jsonl`` is produced by this module so the
360-450 record set stays reviewable and regenerable. Paraphrases share
``group_id`` and must never be split across train / val / test.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from llm_router.training.dataset import Language, RoutingExample, write_dataset

# Easy tasks: local is sufficient. Hard tasks: frontier is needed.
# Each inner tuple is (canonical prompt, paraphrase). Groups stay monolingual
# except for a small bilingual slice appended later.

_SANITIZER_EASY_EN: tuple[tuple[str, str], ...] = (
    (
        "Polish this short paragraph and fix grammar: The team are going to the office tomorrow.",
        "Please lightly rewrite the following short paragraph for clarity: The team are going to the office tomorrow.",
    ),
    (
        "Rewrite this two-sentence note so it sounds polite: Send the file. I need it today.",
        "Make this brief note more polite without adding new facts: Send the file. I need it today.",
    ),
    (
        "Fix spelling in this short product blurb: Our aplication help users organise reciepts.",
        "Correct the spelling in this short blurb and keep the meaning: Our aplication help users organise reciepts.",
    ),
    (
        "Short paragraph polish: The meeting start at 9am and we will reviewing the draft.",
        "Clean up grammar in this short paragraph: The meeting start at 9am and we will reviewing the draft.",
    ),
    (
        "Rewrite this simple sentence in active voice: The report was submitted by Ana.",
        "Convert this short sentence to active voice: The report was submitted by Ana.",
    ),
    (
        "Make this short email friendlier: Need the numbers by Friday.",
        "Soften the tone of this brief email: Need the numbers by Friday.",
    ),
    (
        "Polish this short caption: photo of the new office lobby with plants.",
        "Rewrite this short caption so it reads smoothly: photo of the new office lobby with plants.",
    ),
    (
        "Fix punctuation in this short paragraph: Lets ship today we already tested the build",
        "Add punctuation and lightly polish this short line: Lets ship today we already tested the build",
    ),
)

_SANITIZER_HARD_EN: tuple[tuple[str, str], ...] = (
    (
        "Rewrite this dense academic paragraph for a journal, preserving citations, hedging, "
        "technical terms, and the author's argument structure. Flag every claim that lacks a source. "
        "Do not simplify methodology language. Keep the register formal and the length within 5%.",
        "Perform a multi-constraint academic rewrite: keep citations, hedging, technical vocabulary, "
        "and argument order; flag unsourced claims; preserve formal register and length within 5%.",
    ),
    (
        "Sanitize this heavily flagged technical incident note. Remove secrets, keep timestamps, "
        "preserve CVE identifiers, retain the causal chain, and rewrite for an external auditor "
        "without dropping compliance language.",
        "Rewrite the flagged incident report for an external auditor: strip secrets, keep timestamps "
        "and CVE ids, preserve the causal chain, and retain compliance wording.",
    ),
    (
        "Translate the register of this legal-academic abstract into plain language while keeping "
        "every statutory citation, defined term, and limitation clause intact. Mark any sentence "
        "whose meaning would change if a qualifier were dropped.",
        "Produce a plain-language rewrite of the legal-academic abstract that still preserves every "
        "citation, defined term, and limitation clause, and mark meaning-changing qualifier drops.",
    ),
    (
        "Rewrite this multi-constraint methods section: keep statistical notation, sample sizes, "
        "exclusion criteria, and ethics approval IDs. Improve flow. Do not invent results. "
        "Highlight any causal claim that the design cannot support.",
        "Edit the methods section under multiple constraints: preserve notation, sample sizes, "
        "exclusions, and ethics IDs; improve flow; invent nothing; flag unsupported causal claims.",
    ),
    (
        "Heavily flagged rewrite: this policy draft mixes marketing claims with regulatory duties. "
        "Separate puffery from obligations, keep defined terms, preserve cross-references, and "
        "list every sentence that could be read as a guarantee.",
        "Rewrite the mixed marketing/regulatory policy draft: separate puffery from duties, keep "
        "defined terms and cross-references, and list sentences that could be read as guarantees.",
    ),
    (
        "Academic rewrite with citation constraints: paraphrase without plagiarism, keep the "
        "original footnote anchors, preserve Latin legal phrases, and do not collapse distinct "
        "arguments into one paragraph.",
        "Paraphrase the academic passage without plagiarism: retain footnote anchors and Latin "
        "legal phrases, and keep distinct arguments in separate paragraphs.",
    ),
    (
        "Dense technical rewrite of this cryptographic protocol description. Keep every MUST/SHOULD "
        "requirement, preserve state-machine order, and flag any ambiguous pronoun that could "
        "change the security argument.",
        "Rewrite the protocol description while preserving MUST/SHOULD requirements and "
        "state-machine order; flag pronouns that could change the security argument.",
    ),
    (
        "Multi-constraint sanitizer pass: remove personal data, keep medical dosages, preserve "
        "negation, retain uncertainty language, and produce both a clinician version and a "
        "patient version that do not contradict each other.",
        "Sanitize the clinical note under several constraints: strip personal data, keep dosages, "
        "preserve negation and uncertainty, and write non-contradictory clinician and patient versions.",
    ),
)

_SANITIZER_EASY_BG: tuple[tuple[str, str], ...] = (
    (
        "Пренапиши този кратък абзац по-ясно, без да променяш смисъла: Екипът отива в офиса утре.",
        "Леко редактирай краткия абзац за яснота: Екипът отива в офиса утре.",
    ),
    (
        "Поправи граматиката в това кратко изречение: Срещата започва в 9 и ние ще преглежда проекта.",
        "Коригирай граматиката в краткото изречение, запази смисъла: Срещата започва в 9 и ние ще преглежда проекта.",
    ),
    (
        "Направи тази кратка бележка по-учтива: Прати файла. Трябва ми днес.",
        "Пренапиши кратката бележка с по-учтив тон: Прати файла. Трябва ми днес.",
    ),
    (
        "Кратка редакция: оправи правописа в текста Нашето приложение помага на потребители.",
        "Поправи правописните грешки в краткия текст и запази смисъла.",
    ),
    (
        "Пренапиши краткото изречение в деятелен залог: Докладът беше предаден от Ана.",
        "Преобразувай краткото изречение в деятелен залог: Докладът беше предаден от Ана.",
    ),
    (
        "Направи краткия имейл по-дружелюбен: Трябват ми числата до петък.",
        "Смекчи тона на краткия имейл: Трябват ми числата до петък.",
    ),
    (
        "Редактирай краткия надпис: снимка на новото фоайе с растения.",
        "Пренапиши краткия надпис да звучи гладко: снимка на новото фоайе с растения.",
    ),
    (
        "Добави пунктуация в краткия абзац: Да пуснем днес вече тествахме билда",
        "Сложи пунктуация и леко изглади краткия ред: Да пуснем днес вече тествахме билда",
    ),
)

_SANITIZER_HARD_BG: tuple[tuple[str, str], ...] = (
    (
        "Преработи този плътен академичен абзац за научно списание. Запази цитатите, уговорките, "
        "терминологията и структурата на аргумента. Маркирай всяко твърдение без източник. "
        "Не опростявай методологичния език. Запази официалния регистър и дължината в рамките на 5%.",
        "Направи академична редакция с много ограничения: запази цитати, уговорки, термини и ред "
        "на аргументите; маркирай твърдения без източник; дръж официален регистър и дължина ±5%.",
    ),
    (
        "Санитизирай силно маркираната техническа бележка за инцидент. Премахни тайни, запази "
        "времевите печати и CVE идентификаторите, запази причинно-следствената верига и пренапиши "
        "за външен одитор без да махаш езика за съответствие.",
        "Пренапиши доклада за инцидент за външен одитор: махни тайни, запази печати и CVE, "
        "запази причинната верига и формулировките за съответствие.",
    ),
    (
        "Преведи регистъра на това правно-академично резюме към разбираем език, като запазиш "
        "всяко законово позоваване, дефиниран термин и ограничителна клауза. Маркирай изречения, "
        "чийто смисъл би се променил при махане на квалификатор.",
        "Направи разбираема редакция на правно-академичното резюме със запазени позовавания, "
        "дефинирани термини и ограничителни клаузи; маркирай опасни махания на квалификатори.",
    ),
    (
        "Редакция с много ограничения на раздела за методи: запази статистическата нотация, "
        "размерите на извадките, критериите за изключване и номерата на етично одобрение. "
        "Не измисляй резултати. Маркирай причинни твърдения, които дизайнът не подкрепя.",
        "Редактирай методите при няколко ограничения: запази нотация, извадки, изключвания и "
        "етични номера; не измисляй резултати; маркирай неподкрепени причинни твърдения.",
    ),
    (
        "Силно маркирана редакция: черновата смесва маркетингови твърдения с регулаторни задължения. "
        "Отдели рекламата от задълженията, запази дефинираните термини и кръстосаните препратки "
        "и изброй изреченията, които могат да се четат като гаранция.",
        "Пренапиши смесената маркетингово-регулаторна чернова: отдели реклама от задължения, "
        "запази термини и препратки, изброй изречения, които звучат като гаранция.",
    ),
    (
        "Академична редакция с ограничения за цитиране: перифразирай без плагиатство, запази "
        "котвите на бележките под линия, запази латинските правни изрази и не сливай различни "
        "аргументи в един абзац.",
        "Перифразирай академичния пасаж без плагиатство: запази бележките под линия и латинските "
        "правни изрази и дръж различните аргументи в отделни абзаци.",
    ),
    (
        "Плътна техническа редакция на описанието на криптографски протокол. Запази всяко "
        "изискване MUST/SHOULD, запази реда на състоянията и маркирай двусмислени местоимения, "
        "които могат да променят аргумента за сигурност.",
        "Пренапиши описанието на протокола, като запазиш MUST/SHOULD и реда на състоянията; "
        "маркирай местоимения, които променят аргумента за сигурност.",
    ),
    (
        "Санитизиращ пас с много ограничения: премахни лични данни, запази медицинските дози, "
        "запази отрицанията и езика на несигурност и напиши версия за клиницист и версия за "
        "пациент, които не си противоречат.",
        "Санитизирай клиничната бележка при няколко ограничения: махни лични данни, запази дози, "
        "отрицания и несигурност; напиши съгласувани версии за клиницист и пациент.",
    ),
)

_RAG_EASY_EN: tuple[tuple[str, str], ...] = (
    (
        "What does Article 15 of the GDPR say about the right of access? Quote the core duty.",
        "Single-article lookup: summarize GDPR Article 15 right of access in two sentences.",
    ),
    (
        "According to Article 6 GDPR, list the lawful bases for processing. Keep it short.",
        "Look up GDPR Article 6 and list the lawful bases without extra commentary.",
    ),
    (
        "What is the deadline in Article 12 GDPR for responding to a data-subject request?",
        "Find the response deadline stated in GDPR Article 12 and answer in one sentence.",
    ),
    (
        "Quote the definition of personal data from GDPR Article 4(1).",
        "Single-article lookup: give the GDPR Article 4(1) definition of personal data.",
    ),
    (
        "What right does GDPR Article 17 grant? Answer with the article name and one sentence.",
        "Look up GDPR Article 17 and name the right it grants.",
    ),
    (
        "Under Article 33 GDPR, when must a personal-data breach be notified to the authority?",
        "Single-article lookup: state the GDPR Article 33 notification trigger and timing.",
    ),
    (
        "What does Article 5 GDPR require as the purpose-limitation principle?",
        "Look up GDPR Article 5 and restate the purpose-limitation principle briefly.",
    ),
    (
        "Find the definition of controller in GDPR Article 4 and quote it.",
        "Single-article lookup: quote the GDPR Article 4 definition of controller.",
    ),
)

_RAG_HARD_EN: tuple[tuple[str, str], ...] = (
    (
        "Compare how Directive (EU) 2019/1937 on whistleblowing was transposed into Bulgarian law. "
        "Identify edge cases for cross-border reports, internal vs external channels, and any "
        "gap between the directive's material scope and the national statute.",
        "Multi-statute EU-BG transposition analysis of Directive 2019/1937: cross-border reporting "
        "edge cases, channel hierarchy, and material-scope gaps versus the Bulgarian act.",
    ),
    (
        "A Bulgarian employer processes employee health data and uses a US processor. Reconcile "
        "GDPR Chapter V transfer rules, the Bulgarian Health Act confidentiality duties, and "
        "EDPB guidance. Flag conflicts and the stricter applicable obligation.",
        "Edge-case legal reasoning across GDPR transfer rules, the Bulgarian Health Act, and EDPB "
        "guidance for employee health data sent to a US processor. Identify the stricter duty.",
    ),
    (
        "Does a Bulgarian municipality's CCTV programme satisfy GDPR necessity and the Law on "
        "the Ministry of Interior? Walk through lawful basis, DPIA triggers, retention, and "
        "the interaction with national security exemptions.",
        "Multi-statute analysis of municipal CCTV under GDPR and Bulgarian MOI law: lawful basis, "
        "DPIA, retention, and national-security exemption edge cases.",
    ),
    (
        "Explain the transposition gap if Bulgarian consumer law still uses a 14-day withdrawal "
        "rule while a newer EU directive extends digital-content remedies. Which rule wins for "
        "a mixed goods-and-software contract, and why?",
        "EU-BG transposition edge case: 14-day withdrawal versus newer digital-content remedies "
        "in a mixed goods-and-software contract. Decide which rule applies and why.",
    ),
    (
        "Reconcile the Bulgarian Personal Data Protection Act with GDPR on administrative fines "
        "for public authorities. Cover competence, ceilings, and whether a sectoral regulator "
        "can impose a parallel sanction for the same facts.",
        "Multi-statute reasoning on GDPR fines for Bulgarian public authorities: competence, "
        "ceilings, and parallel sectoral sanctions for the same facts.",
    ),
    (
        "A whistleblower reports a cross-border VAT fraud scheme involving a Bulgarian parent "
        "and an EU subsidiary. Analyse Directive 2019/1937 protections, Bulgarian criminal-procedure "
        "duties, and whether internal reporting is mandatory before going external.",
        "Edge-case whistleblowing analysis across Directive 2019/1937 and Bulgarian criminal "
        "procedure for cross-border VAT fraud. Is internal reporting mandatory first?",
    ),
    (
        "Map the obligations when a Bulgarian hospital shares genomic data with a research "
        "consortium under GDPR, the Health Act, and the EU Data Governance Act. Identify the "
        "strictest consent and purpose-limitation rule.",
        "Multi-statute EU-BG analysis of hospital genomic-data sharing under GDPR, the Health Act, "
        "and the Data Governance Act. Which consent rule is strictest?",
    ),
    (
        "Interpret whether a Bulgarian SaaS vendor can rely on legitimate interest for product "
        "analytics after Schrems II, given a US sub-processor and a customer DPA that forbids "
        "onward transfers. Cite the conflicting instruments and propose a compliant path.",
        "Edge-case transfer analysis after Schrems II for a Bulgarian SaaS vendor with a US "
        "sub-processor and a DPA that bans onward transfers. Cite conflicts and a compliant path.",
    ),
)

_RAG_EASY_BG: tuple[tuple[str, str], ...] = (
    (
        "Какво гласи член 15 от GDPR относно правото на достъп? Цитирай основното задължение.",
        "Справка по един член: обобщи правото на достъп по член 15 GDPR в две изречения.",
    ),
    (
        "Според член 6 GDPR изброй правните основания за обработване. Отговори кратко.",
        "Намери член 6 GDPR и изброй правните основания без допълнителен коментар.",
    ),
    (
        "Какъв е срокът по член 12 GDPR за отговор на искане на субект на данни?",
        "Намери срока за отговор в член 12 GDPR и отговори с едно изречение.",
    ),
    (
        "Цитирай определението за лични данни от член 4, параграф 1 GDPR.",
        "Справка по един член: дай определението за лични данни от член 4, параграф 1 GDPR.",
    ),
    (
        "Какво право дава член 17 GDPR? Отговори с името на правото и едно изречение.",
        "Намери член 17 GDPR и назови правото, което той дава.",
    ),
    (
        "Според член 33 GDPR кога нарушение на сигурността трябва да се съобщи на надзорния орган?",
        "Справка по един член: посочи условието и срока за уведомление по член 33 GDPR.",
    ),
    (
        "Какво изисква член 5 GDPR като принцип за ограничение на целите?",
        "Намери член 5 GDPR и преразкажи накратко принципа за ограничение на целите.",
    ),
    (
        "Намери определението за администратор в член 4 GDPR и го цитирай.",
        "Справка по един член: цитирай определението за администратор от член 4 GDPR.",
    ),
)

_RAG_HARD_BG: tuple[tuple[str, str], ...] = (
    (
        "Сравни как Директива (ЕС) 2019/1937 за защитата на лицата, подаващи сигнали, е транспонирана "
        "в българското право. Посочи гранични случаи при трансгранични сигнали, вътрешни и външни "
        "канали и евентуална празнина между материалния обхват на директивата и националния закон.",
        "Анализ на транспонирането ЕС-България на Директива 2019/1937: гранични случаи при "
        "трансгранични сигнали, йерархия на каналите и празнини в материалния обхват.",
    ),
    (
        "Български работодател обработва здравни данни на служители и ползва обработващ в САЩ. "
        "Съгласувай правилата за трансфер по глава V GDPR, задълженията за тайна по Закона за "
        "здравето и насоките на ЕКЗД. Маркирай конфликтите и по-строгото задължение.",
        "Граничен правен анализ през правилата за трансфер по GDPR, Закона за здравето и насоките "
        "на ЕКЗД при здравни данни, изпратени към обработващ в САЩ. Кое задължение е по-строго?",
    ),
    (
        "Дали програмата за видеонаблюдение на българска община удовлетворява необходимостта по "
        "GDPR и Закона за МВР? Разгледай правно основание, критерии за ОВЗД, срокове за съхранение "
        "и взаимодействието с изключенията за национална сигурност.",
        "Многонормативен анализ на общинско видеонаблюдение по GDPR и ЗМВР: правно основание, "
        "ОВЗД, срокове и гранични случаи с изключения за национална сигурност.",
    ),
    (
        "Обясни празнината при транспониране, ако българското потребителско право още ползва "
        "14-дневен срок за отказ, а по-нова директива на ЕС разширява средствата за защита при "
        "цифрово съдържание. Кое правило важи за смесен договор стоки плюс софтуер и защо?",
        "Граничен случай на транспониране ЕС-България: 14-дневен отказ срещу по-нови средства "
        "за цифрово съдържание при смесен договор. Кое правило се прилага и защо?",
    ),
    (
        "Съгласувай ЗЗЛД с GDPR относно административните глоби за публични органи. Разгледай "
        "компетентност, тавани и дали секторен регулатор може да наложи паралелна санкция "
        "за същите факти.",
        "Многонормативен анализ на глоби по GDPR за български публични органи: компетентност, "
        "тавани и паралелни секторни санкции за същите факти.",
    ),
    (
        "Сигналоподател съобщава за трансгранична схема за ДДС измама с българско дружество майка "
        "и дъщерно дружество в ЕС. Анализирай защитата по Директива 2019/1937, задълженията по "
        "НПК и дали вътрешният сигнал е задължителен преди външния.",
        "Граничен анализ на сигнализирането по Директива 2019/1937 и НПК при трансгранична ДДС "
        "измама. Задължителен ли е първо вътрешният канал?",
    ),
    (
        "Картографирай задълженията, когато българска болница споделя геномни данни с изследователски "
        "консорциум по GDPR, Закона за здравето и Акта за управление на данните. Посочи най-строгото "
        "правило за съгласие и ограничение на целите.",
        "Многонормативен анализ ЕС-България при споделяне на геномни данни от болница по GDPR, "
        "Закона за здравето и Акта за управление на данните. Кое правило за съгласие е най-строго?",
    ),
    (
        "Прецени дали български SaaS доставчик може да се позове на легитимен интерес за продуктова "
        "аналитика след Schrems II при подобработващ в САЩ и DPA, което забранява последващи "
        "трансфери. Цитирай конфликтуващите актове и предложи съответстващ път.",
        "Граничен анализ на трансфери след Schrems II за български SaaS доставчик с подобработващ "
        "в САЩ и DPA, което забранява последващи трансфери. Цитирай конфликтите и съответстващ път.",
    ),
)

_SUM_EASY_EN: tuple[tuple[str, str], ...] = (
    (
        "Summarize in one sentence: The library opens at 9 and closes at 18 on weekdays.",
        "Give a one-sentence summary: The library opens at 9 and closes at 18 on weekdays.",
    ),
    (
        "Write a two-sentence summary of this short note: The picnic is moved to Sunday because of rain.",
        "Summarize this short note in two sentences: The picnic is moved to Sunday because of rain.",
    ),
    (
        "Summarize the following short paragraph for a busy reader: Tickets are sold at the door only.",
        "Provide a brief summary of this short paragraph: Tickets are sold at the door only.",
    ),
    (
        "One-sentence summary: The train to Plovdiv leaves at 7:40 from track 3.",
        "Summarize in a single sentence: The train to Plovdiv leaves at 7:40 from track 3.",
    ),
    (
        "Summarize this short announcement: The office will be closed on Monday for maintenance.",
        "Give a short summary of the announcement: The office will be closed on Monday for maintenance.",
    ),
    (
        "Briefly summarize: Please upload the signed form before noon on Thursday.",
        "Write a one-line summary: Please upload the signed form before noon on Thursday.",
    ),
)

_SUM_HARD_EN: tuple[tuple[str, str], ...] = (
    (
        "Summarize this multi-section policy for counsel: include exceptions, effective dates, "
        "cross-border scope, and any conflict between the retention schedule and the litigation hold.",
        "Produce a counsel-ready summary of the multi-section policy covering exceptions, dates, "
        "cross-border scope, and retention versus litigation-hold conflicts.",
    ),
    (
        "Write a structured summary of the incident timeline, root-cause hypotheses, dissenting "
        "engineer notes, and residual risk. Do not drop contradictory evidence.",
        "Summarize the incident with timeline, root-cause hypotheses, dissenting notes, and "
        "residual risk, keeping contradictory evidence visible.",
    ),
    (
        "Summarize the comparative study across three jurisdictions, preserving methodology "
        "limits, sample bias, and findings that failed statistical significance.",
        "Create a methods-aware summary of the three-jurisdiction study, including bias, limits, "
        "and non-significant findings.",
    ),
    (
        "Provide an executive summary of the merger diligence memo: material contracts, change-of-control "
        "clauses, regulatory approvals, and unresolved indemnities.",
        "Summarize the merger diligence memo for executives: contracts, change-of-control, "
        "approvals, and unresolved indemnities.",
    ),
    (
        "Summarize the clinical protocol deviations, their impact on the primary endpoint, and "
        "whether the statistical analysis plan still applies.",
        "Write a rigorous summary of protocol deviations, endpoint impact, and whether the SAP "
        "still applies.",
    ),
    (
        "Condense the multi-party settlement draft while preserving conditions precedent, "
        "carve-outs, and the order of payments.",
        "Summarize the settlement draft without dropping conditions precedent, carve-outs, or "
        "payment order.",
    ),
)

_SUM_EASY_BG: tuple[tuple[str, str], ...] = (
    (
        "Обобщи в едно изречение: Библиотеката отваря в 9 и затваря в 18 в делнични дни.",
        "Дай резюме в едно изречение: Библиотеката отваря в 9 и затваря в 18 в делнични дни.",
    ),
    (
        "Напиши резюме в две изречения: Пикникът се мести в неделя заради дъжд.",
        "Обобщи кратката бележка в две изречения: Пикникът се мести в неделя заради дъжд.",
    ),
    (
        "Обобщи краткия абзац за зает читател: Билетите се продават само на входа.",
        "Дай кратко резюме на абзаца: Билетите се продават само на входа.",
    ),
    (
        "Резюме в едно изречение: Влакът за Пловдив тръгва в 7:40 от коловоз 3.",
        "Обобщи с едно изречение: Влакът за Пловдив тръгва в 7:40 от коловоз 3.",
    ),
    (
        "Обобщи краткото съобщение: Офисът ще бъде затворен в понеделник за профилактика.",
        "Дай кратко резюме: Офисът ще бъде затворен в понеделник за профилактика.",
    ),
    (
        "Кратко обобщение: Моля, качете подписания формуляр преди обяд в четвъртък.",
        "Напиши резюме в един ред: Моля, качете подписания формуляр преди обяд в четвъртък.",
    ),
)

_SUM_HARD_BG: tuple[tuple[str, str], ...] = (
    (
        "Обобщи многоразделната политика за юрисконсулт: включи изключения, дати на влизане в сила, "
        "трансграничен обхват и конфликт между графика за съхранение и litigation hold.",
        "Направи резюме за юрисконсулт на многоразделната политика: изключения, дати, "
        "трансграничен обхват и конфликт съхранение срещу litigation hold.",
    ),
    (
        "Напиши структурирано резюме на времевата линия на инцидента, хипотезите за първопричина, "
        "особените мнения на инженерите и остатъчния риск. Не махай противоречиви доказателства.",
        "Обобщи инцидента с времева линия, хипотези, особени мнения и остатъчен риск, като "
        "запазиш противоречивите доказателства.",
    ),
    (
        "Обобщи сравнителното изследване в три юрисдикции, като запазиш ограниченията на метода, "
        "извадковото изкривяване и резултатите без статистическа значимост.",
        "Създай резюме на изследването в три юрисдикции с ограничения, изкривяване и "
        "незначими резултати.",
    ),
    (
        "Дай резюме за ръководството на меморандума за дю дилиджънс: съществени договори, клаузи "
        "за смяна на контрол, регулаторни одобрения и нерешени обезщетения.",
        "Обобщи меморандума за дю дилиджънс: договори, смяна на контрол, одобрения и "
        "нерешени обезщетения.",
    ),
    (
        "Обобщи отклоненията от клиничния протокол, влиянието им върху първичната крайна точка "
        "и дали планът за статистически анализ все още важи.",
        "Напиши строго резюме на отклоненията от протокола, влиянието върху крайната точка и "
        "валидността на статистическия план.",
    ),
    (
        "Съкрати проекта за многостранно спогодба, като запазиш отлагателните условия, "
        "изключенията и реда на плащанията.",
        "Обобщи проекта за спогодба без да махаш отлагателни условия, изключения или реда на плащанията.",
    ),
)

_EXT_EASY_EN: tuple[tuple[str, str], ...] = (
    (
        "Extract the date and the sender from: On 12 March 2024, Maria Petrova submitted the form.",
        "Pull out the date and sender: On 12 March 2024, Maria Petrova submitted the form.",
    ),
    (
        "Extract the invoice number and total: Invoice INV-1042, total 80 EUR.",
        "Find the invoice number and total in: Invoice INV-1042, total 80 EUR.",
    ),
    (
        "List the email address in this short line: Contact support at help@example.com.",
        "Extract the email from: Contact support at help@example.com.",
    ),
    (
        "Extract the city name: The workshop will be held in Varna next week.",
        "Find the city mentioned here: The workshop will be held in Varna next week.",
    ),
    (
        "Extract the product SKU: Please reorder SKU-7781 before Friday.",
        "Pull the SKU from: Please reorder SKU-7781 before Friday.",
    ),
    (
        "Extract the phone number: Call +359 2 123 4567 for the front desk.",
        "Find the phone number in: Call +359 2 123 4567 for the front desk.",
    ),
)

_EXT_HARD_EN: tuple[tuple[str, str], ...] = (
    (
        "Extract every obligation, deadline, exception, and cross-reference from the attached "
        "multi-party processing agreement, and normalize party names across schedules.",
        "From the multi-party DPA, extract obligations, deadlines, exceptions, and cross-references, "
        "and normalize party names across schedules.",
    ),
    (
        "Build a structured table of claims, evidence citations, and missing exhibits from this "
        "long pleading. Flag internal contradictions.",
        "Extract claims, citations, and missing exhibits from the long pleading and flag "
        "internal contradictions.",
    ),
    (
        "Extract nested financial covenants, cure periods, and default triggers from the credit "
        "agreement, including definitions that modify the numeric thresholds.",
        "Pull nested covenants, cure periods, and default triggers from the credit agreement, "
        "including definitions that change numeric thresholds.",
    ),
    (
        "From the bilingual contract, extract governing-law clauses, notice mechanics, and any "
        "mismatch between the English and Bulgarian versions.",
        "Extract governing law, notice mechanics, and EN/BG mismatches from the bilingual contract.",
    ),
    (
        "Extract the full chain of data recipients, transfer tools, and subprocessors from the "
        "DPIA, including recipients mentioned only in footnotes.",
        "Build the recipient/transfer/subprocessor chain from the DPIA, including footnote-only "
        "recipients.",
    ),
    (
        "Extract temporal constraints and dependency edges from the project plan: what cannot "
        "start until which approval, and which dates are hard legal deadlines.",
        "Identify dependency edges and hard legal deadlines in the project plan, including "
        "approvals that gate later work.",
    ),
)

_EXT_EASY_BG: tuple[tuple[str, str], ...] = (
    (
        "Извлечи датата и подателя от: На 12 март 2024 г. Мария Петрова подаде формуляра.",
        "Извади датата и подателя: На 12 март 2024 г. Мария Петрова подаде формуляра.",
    ),
    (
        "Извлечи номера на фактурата и сумата: Фактура INV-1042, общо 80 EUR.",
        "Намери номера и сумата във: Фактура INV-1042, общо 80 EUR.",
    ),
    (
        "Посочи имейл адреса в краткия ред: Пишете на help@example.com.",
        "Извлечи имейла от: Пишете на help@example.com.",
    ),
    (
        "Извлечи името на града: Работилницата ще се проведе във Варна следващата седмица.",
        "Намери града тук: Работилницата ще се проведе във Варна следващата седмица.",
    ),
    (
        "Извлечи SKU на продукта: Моля, поръчайте отново SKU-7781 преди петък.",
        "Извади SKU от: Моля, поръчайте отново SKU-7781 преди петък.",
    ),
    (
        "Извлечи телефонния номер: Обадете се на +359 2 123 4567 за рецепция.",
        "Намери телефона в: Обадете се на +359 2 123 4567 за рецепция.",
    ),
)

_EXT_HARD_BG: tuple[tuple[str, str], ...] = (
    (
        "Извлечи всяко задължение, срок, изключение и кръстосана препратка от многостранното "
        "споразумение за обработване и нормализирай имената на страните в приложенията.",
        "От многостранното споразумение извлечи задължения, срокове, изключения и препратки "
        "и нормализирай имената на страните.",
    ),
    (
        "Построй структурирана таблица с твърдения, цитати на доказателства и липсващи приложения "
        "от дългата искова молба. Маркирай вътрешни противоречия.",
        "Извлечи твърдения, цитати и липсващи приложения от исковата молба и маркирай "
        "вътрешни противоречия.",
    ),
    (
        "Извлечи вложените финансови ковенанти, сроковете за отстраняване и тригерите за неизпълнение "
        "от кредитния договор, включително дефиниции, които променят числовите прагове.",
        "Извади ковенанти, срокове за отстраняване и тригери за неизпълнение от кредитния договор, "
        "включително дефиниции, които местят праговете.",
    ),
    (
        "От двуезичния договор извлечи клаузите за приложимо право, реда за уведомления и всяко "
        "несъответствие между английската и българската версия.",
        "Извлечи приложимо право, уведомления и несъответствия EN/BG от двуезичния договор.",
    ),
    (
        "Извлечи пълната верига от получатели на данни, инструменти за трансфер и подобработващи "
        "от ОВЗД, включително получатели, споменати само в бележки под линия.",
        "Построй веригата получатели/трансфер/подобработващи от ОВЗД, включително получатели "
        "само в бележки под линия.",
    ),
    (
        "Извлечи времевите ограничения и зависимостите от проектния план: какво не може да започне "
        "преди кое одобрение и кои дати са твърди законови срокове.",
        "Определи зависимостите и твърдите законови срокове в проектния план, включително "
        "одобрения, които блокират следващи стъпки.",
    ),
)

_CODE_EASY_EN: tuple[tuple[str, str], ...] = (
    (
        "What is 17 + 25? Reply with the number only.",
        "Add 17 and 25 and return only the number.",
    ),
    (
        "Convert 3 kilometers to meters. Short answer.",
        "How many meters are in 3 kilometers? Short answer.",
    ),
    (
        "Is 91 a prime number? Answer yes or no.",
        "Tell me whether 91 is prime. Yes or no.",
    ),
    (
        "Sort these numbers ascending: 4, 1, 3. Return the list.",
        "Return 4, 1, 3 sorted ascending.",
    ),
    (
        "What is the capital of Bulgaria? One word.",
        "Name the capital of Bulgaria in one word.",
    ),
    (
        "Reverse the string abc. Return only the reversed string.",
        "Reverse abc and output only the result.",
    ),
)

_CODE_HARD_EN: tuple[tuple[str, str], ...] = (
    (
        "Prove that the given Python snippet is O(n log n) step by step, then derive a tighter "
        "bound if the input is already nearly sorted. Include a counterexample for a naive analysis.",
        "Step-by-step complexity proof that the Python snippet is O(n log n), a tighter bound for "
        "nearly sorted input, and a counterexample to the naive analysis.",
    ),
    (
        "Debug this concurrent Python service: identify the race, propose a lock ordering, and "
        "show why the current retry loop can deadlock under timeout.",
        "Analyse the concurrent Python service for races, propose lock ordering, and explain the "
        "deadlock risk in the retry loop.",
    ),
    (
        "Derive the closed form of the recurrence T(n) = 2T(n/2) + n log n and prove it by "
        "induction. Then implement a numerically stable version in Python.",
        "Solve T(n) = 2T(n/2) + n log n, prove the closed form by induction, and implement a "
        "stable Python version.",
    ),
    (
        "Review this SQL migration for correctness: multi-step backfill, transactional boundaries, "
        "and a rollback plan if the unique index build fails halfway.",
        "Analyse the SQL migration step by step: backfill, transactions, and rollback if the "
        "unique index build fails halfway.",
    ),
    (
        "Design an algorithm for streaming median with memory limits, prove its error bound, and "
        "compare it with a heap-based exact method.",
        "Provide a streaming-median algorithm under memory limits, prove the error bound, and "
        "compare it with an exact heap method.",
    ),
    (
        "Formally verify the invariants of this allocator: no overlapping live blocks, coalescing "
        "preserves alignment, and free-list cycles are impossible. Give a counterexample if an "
        "invariant fails.",
        "Check allocator invariants formally: no overlaps, alignment after coalescing, no free-list "
        "cycles. Provide a counterexample if one fails.",
    ),
)

_CODE_EASY_BG: tuple[tuple[str, str], ...] = (
    (
        "Колко е 17 + 25? Отговори само с числото.",
        "Събери 17 и 25 и върни само числото.",
    ),
    (
        "Преобразувай 3 километра в метри. Кратък отговор.",
        "Колко метра има в 3 километра? Кратък отговор.",
    ),
    (
        "Просто число ли е 91? Отговори с да или не.",
        "Кажи дали 91 е просто число. Да или не.",
    ),
    (
        "Сортирай числата възходящо: 4, 1, 3. Върни списъка.",
        "Върни 4, 1, 3 сортирани възходящо.",
    ),
    (
        "Коя е столицата на България? Една дума.",
        "Назови столицата на България с една дума.",
    ),
    (
        "Обърни низа abc. Върни само обърнатия низ.",
        "Обърни abc и изведи само резултата.",
    ),
)

_CODE_HARD_BG: tuple[tuple[str, str], ...] = (
    (
        "Докажи стъпка по стъпка, че даденият Python фрагмент е O(n log n), после изведи по-строга "
        "граница ако входът е почти сортиран. Включи контрапример за наивния анализ.",
        "Доказателство стъпка по стъпка, че фрагментът е O(n log n), по-строга граница при почти "
        "сортиран вход и контрапример за наивния анализ.",
    ),
    (
        "Открий грешката в конкурентната Python услуга: намери състезанието, предложи ред на "
        "заключване и покажи защо текущият retry цикъл може да блокира при timeout.",
        "Анализирай конкурентната Python услуга за race conditions, предложи ред на заключване "
        "и обясни риска от deadlock в retry цикъла.",
    ),
    (
        "Изведи затворената форма на рекуренцията T(n) = 2T(n/2) + n log n и я докажи по "
        "индукция. После реализирай числено стабилна версия на Python.",
        "Реши T(n) = 2T(n/2) + n log n, докажи затворената форма по индукция и напиши "
        "стабилна реализация на Python.",
    ),
    (
        "Прегледай тази SQL миграция за коректност: многостъпков backfill, транзакционни граници "
        "и план за rollback ако изграждането на уникалния индекс спре по средата.",
        "Анализирай SQL миграцията стъпка по стъпка: backfill, транзакции и rollback ако "
        "уникалният индекс не се изгради докрай.",
    ),
    (
        "Проектирай алгоритъм за поточна медиана с лимит на паметта, докажи границата на грешката "
        "и го сравни с точен метод с heap.",
        "Дай алгоритъм за поточна медиана при лимит на паметта, докажи грешката и сравни с "
        "точен heap метод.",
    ),
    (
        "Формално провери инвариантите на този алокатор: няма застъпващи се живи блокове, "
        "сливането пази подравняването и цикли в free-list са невъзможни. Дай контрапример, "
        "ако инвариант пада.",
        "Провери формално инвариантите на алокатора: без застъпвания, подравняване след сливане, "
        "без цикли. Дай контрапример, ако някой пада.",
    ),
)

_BANKS: tuple[tuple[str, Language, int, tuple[tuple[str, str], ...]], ...] = (
    ("ai_sanitizator", "en", 1, _SANITIZER_EASY_EN),
    ("ai_sanitizator", "en", 0, _SANITIZER_HARD_EN),
    ("ai_sanitizator", "bg", 1, _SANITIZER_EASY_BG),
    ("ai_sanitizator", "bg", 0, _SANITIZER_HARD_BG),
    ("user-rights-rag", "en", 1, _RAG_EASY_EN),
    ("user-rights-rag", "en", 0, _RAG_HARD_EN),
    ("user-rights-rag", "bg", 1, _RAG_EASY_BG),
    ("user-rights-rag", "bg", 0, _RAG_HARD_BG),
    ("summarization", "en", 1, _SUM_EASY_EN),
    ("summarization", "en", 0, _SUM_HARD_EN),
    ("summarization", "bg", 1, _SUM_EASY_BG),
    ("summarization", "bg", 0, _SUM_HARD_BG),
    ("extraction", "en", 1, _EXT_EASY_EN),
    ("extraction", "en", 0, _EXT_HARD_EN),
    ("extraction", "bg", 1, _EXT_EASY_BG),
    ("extraction", "bg", 0, _EXT_HARD_BG),
    ("code_math", "en", 1, _CODE_EASY_EN),
    ("code_math", "en", 0, _CODE_HARD_EN),
    ("code_math", "bg", 1, _CODE_EASY_BG),
    ("code_math", "bg", 0, _CODE_HARD_BG),
)

# Extra bilingual groups: EN + BG variants of the same task share group_id.
_BILINGUAL_GROUPS: tuple[tuple[str, int, str, str], ...] = (
    (
        "ai_sanitizator",
        1,
        "Short paragraph polish: replace slang and keep the original meaning of this two-line note.",
        "Кратка редакция на абзац: махни жаргона и запази смисъла на двуредовата бележка.",
    ),
    (
        "ai_sanitizator",
        0,
        "Multi-constraint academic rewrite of a heavily flagged technical manuscript with citation "
        "and register limits.",
        "Академична редакция с много ограничения на силно маркиран технически ръкопис с лимити "
        "за цитати и регистър.",
    ),
    (
        "user-rights-rag",
        1,
        "Single-article lookup: what is the GDPR Article 21 right to object?",
        "Справка по един член: какво е правото на възражение по член 21 GDPR?",
    ),
    (
        "user-rights-rag",
        0,
        "Multi-statute EU-BG transposition edge case for whistleblowing channels and cross-border "
        "reports under Directive 2019/1937.",
        "Граничен случай на транспониране ЕС-България за канали за сигнали и трансгранични "
        "сигнали по Директива 2019/1937.",
    ),
    (
        "summarization",
        1,
        "Summarize this short status update in one sentence for a teammate.",
        "Обобщи кратката актуализация на статуса в едно изречение за колега.",
    ),
    (
        "code_math",
        0,
        "Prove the loop invariant step by step and analyse the complexity of the Python routine.",
        "Докажи инварианта на цикъла стъпка по стъпка и анализирай сложността на Python рутината.",
    ),
)


def _instruction_variant(prompt: str, language: Language) -> str:
    if language == "bg":
        return f"Изпълни задачата точно както е зададена. {prompt}"
    return f"Complete the task exactly as specified. {prompt}"


def _token_count(text: str) -> int:
    return max(1, len(text.split()))


def _qualities(local_sufficient: int, index: int) -> tuple[float, float]:
    jitter = (index % 5) * 0.01
    if local_sufficient == 1:
        local_quality = round(min(0.98, 0.90 + jitter), 2)
        frontier_quality = round(min(0.99, 0.94 + jitter), 2)
    else:
        local_quality = round(max(0.38, 0.52 - jitter), 2)
        frontier_quality = round(min(0.97, 0.88 + jitter), 2)
    return local_quality, frontier_quality


def _completion_tokens(domain: str, local_sufficient: int) -> int:
    if domain == "extraction":
        return 24 if local_sufficient else 180
    if domain == "summarization":
        return 40 if local_sufficient else 220
    if domain == "code_math":
        return 16 if local_sufficient else 320
    if domain == "user-rights-rag":
        return 60 if local_sufficient else 280
    return 80 if local_sufficient else 360


def build_benchmark_records() -> list[RoutingExample]:
    """Return the deterministic bilingual benchmark (target 360-450 rows)."""

    records: list[RoutingExample] = []
    serial = 0
    for domain, language, local_sufficient, pairs in _BANKS:
        difficulty = "easy" if local_sufficient == 1 else "hard"
        for pair_index, (canonical, paraphrase) in enumerate(pairs, start=1):
            group_id = f"{domain}-{language}-{difficulty}-{pair_index:02d}"
            variants = (canonical, paraphrase, _instruction_variant(canonical, language))
            for prompt in variants:
                serial += 1
                local_quality, frontier_quality = _qualities(local_sufficient, serial)
                records.append(
                    RoutingExample(
                        id=f"ex-{serial:04d}",
                        group_id=group_id,
                        domain=domain,
                        language=language,
                        prompt=prompt,
                        local_quality=local_quality,
                        frontier_quality=frontier_quality,
                        local_sufficient=local_sufficient,
                        prompt_tokens=_token_count(prompt),
                        completion_tokens=_completion_tokens(domain, local_sufficient),
                    )
                )

    for group_index, (domain, local_sufficient, prompt_en, prompt_bg) in enumerate(
        _BILINGUAL_GROUPS, start=1
    ):
        difficulty = "easy" if local_sufficient == 1 else "hard"
        group_id = f"{domain}-bilingual-{difficulty}-{group_index:02d}"
        bilingual_variants: tuple[tuple[Language, str], ...] = (
            ("en", prompt_en),
            ("bg", prompt_bg),
        )
        for language, prompt in bilingual_variants:
            serial += 1
            local_quality, frontier_quality = _qualities(local_sufficient, serial)
            records.append(
                RoutingExample(
                    id=f"ex-{serial:04d}",
                    group_id=group_id,
                    domain=domain,
                    language=language,
                    prompt=prompt,
                    local_quality=local_quality,
                    frontier_quality=frontier_quality,
                    local_sufficient=local_sufficient,
                    prompt_tokens=_token_count(prompt),
                    completion_tokens=_completion_tokens(domain, local_sufficient),
                )
            )
    return records


def write_benchmark(path: str | Path) -> int:
    records = build_benchmark_records()
    write_dataset(records, path)
    return len(records)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Regenerate data/router_benchmark.jsonl")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/router_benchmark.jsonl"),
        help="JSONL destination",
    )
    args = parser.parse_args(argv)
    count = write_benchmark(args.output)
    print(f"wrote {count} records to {args.output}")


if __name__ == "__main__":
    main()
