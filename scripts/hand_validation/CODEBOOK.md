# Codebook for the hand validation

This codebook is for the coders. It is the same scheme the language model was given, but you apply it on your own,
without seeing what the model answered.

You label **targets** in passages of Romanian news articles. Each target gets two labels:
* a **category**: the area of public life under which the passage discusses it;
* a **polarity**: how the text presents it.

## 1. What counts as a target

A target is something the passage discusses: a **person, institution, party, country, company, social group,
policy, law, project or event**.

* **In the recall sheet** (`1_recall_coder_A.xlsx`), you list the targets yourself.
  * List a target when the passage **evaluates** it, that is, presents it favourably or unfavourably.
  * Also list it when it is the **subject or main object of a clause**. It is then usually neutral.
  * Do not list things mentioned only in passing, dates, or places that are only the setting ("la București").
* **Copy the target exactly** from the passage: the shortest complete noun phrase, e.g. `ministrul Sănătății`, not
  `ministrul Sănătății, care a declarat ieri`. If the passage refers to it only with a pronoun, copy its name from
  earlier in the passage.
* **List each target once** per passage, even if it is mentioned several times. If the passage presents it in two
  ways, choose the polarity that dominates and say so in the comment.
* **In the mention sheets** (`2_mentions_...`, `3_mentions_...`), the target is given. If it is not a real target (a
  fragment, or a word that names nothing), choose `NONE` and `neutral` and write `not a target` in the comment.

## 2. Category

Choose the category of public life under which **this passage** discusses **this target**. Go by the **issue**, not
by the kind of actor. For example, the prime minister can be:
* `GUVERNARE`, for an act of governing;
* `POLITICA_ALEGERI`, as a party leader;
* `FISCAL_BUGET`, for the content of a tax measure.

Which one depends on the passage. Each category in section 4 lists what it includes and excludes. An exclusion
names the neighbouring category to use instead.

* **The last six categories** (`SPORT` to `STIL_DE_VIATA_CONSUM`) are for targets outside public affairs. When the
  passage discusses the public-policy side of such a topic, use the public-affairs category instead:
  * tourism revenue -> `ECONOMIE`;
  * a heat wave -> `ENERGIE_MEDIU`;
  * a stadium built with public money -> `INFRASTRUCTURA`.
* **`NONE`** only when no category fits at all. Then write in the comment why, or which category you would have
  needed.
* **Label what this passage shows.** Do not guess what the rest of the article says.

## 3. Polarity

Polarity is how the **text** presents the target, not what you think of it.

* `negative`: the text presents the target unfavourably.
* `positive`: the text presents it favourably.
* `neutral`: the text presents it without evaluation.

Rules for deciding:
* **Own actions versus things that happen.** A target's own actions and their consequences carry sentiment: "a amânat
  pentru a patra oară" is negative. Things that merely happen to a target (a fire, a storm, an accident) are
  neutral.
* **Routine work** reported without evaluation is neutral ("Ministerul a publicat proiectul").
* **"X, dar Y"** (or "însă"): the polarity follows Y. "Dureroasă, dar necesară" is positive.
* **Irony and rhetorical questions:** use the intended polarity.
* **Hedged claims** keep their polarity: "ar fi ascuns" is negative.
* **Comparisons** evaluate both sides. In "X a făcut mai mult decât Y", X is positive and Y negative.
* **Quoted opinions count.** If someone quoted in the passage criticizes the target, the target is presented
  negatively, even if the journalist does not take sides.

## 4. The categories

In the order of the drop-down lists, grouped by macro-category. The sheet 'categories' in each workbook has the same definitions in short.

### Politics and governance

#### `GUVERNARE` Guvernare și administrație / Governance and public administration

How the executive and public administration govern: the Government, the Prime Minister, ministries, the Presidency acting as an institution, prefects, city halls and county councils, public agencies; their decisions, performance, appointments and conduct in office.

*Includes:* government decisions and emergency ordinances as acts of governing; ministerial performance; local administration; public-sector management and appointments.

*Excludes:* the content of a tax or budget measure (FISCAL_BUGET); party competition and elections (POLITICA_ALEGERI); court cases against officials (JUSTITIE_CORUPTIE).

#### `POLITICA_ALEGERI` Politică de partid și alegeri / Party politics and elections

Political competition: parties, coalitions, political leaders as party actors, campaigns, candidates, polls, elections and electoral processes.

*Includes:* coalition negotiations; party leadership disputes; campaigns and candidates; election organization and results; polls.

*Excludes:* what a governing politician does in office (GUVERNARE); laws voted in Parliament (PARLAMENT_LEGISLATIE).

#### `PARLAMENT_LEGISLATIE` Parlament și legislație / Parliament and legislation

The legislative process and its actors: Parliament, MPs and senators as legislators, draft laws, votes, motions of censure, the Constitution and constitutional review of laws.

*Includes:* draft laws and amendments; parliamentary votes; motions; Constitutional Court rulings on laws.

*Excludes:* the policy domain a law regulates when the text evaluates the policy itself (use that domain).

### Justice and public order

#### `JUSTITIE_CORUPTIE` Justiție, stat de drept și corupție / Justice, rule of law and corruption

The judicial system and the fight against crime by officials: courts, prosecutors (DNA, DIICOT, Parchetul General), judges, investigations, indictments, convictions, corruption and abuse of office.

*Includes:* corruption investigations and trials; independence and conduct of magistrates; justice laws; prosecutions of public figures.

*Excludes:* ordinary street crime and police work (ORDINE_PUBLICA).

#### `ORDINE_PUBLICA` Ordine publică și siguranță / Public order and safety

Crime, police, gendarmerie, emergency services, accidents, fires and emergency response; the safety of citizens in everyday life.

*Includes:* police interventions; crime reports; emergency services' response (ISU, SMURD); road safety.

*Excludes:* crime by public officials (JUSTITIE_CORUPTIE).

### Economy, public finance and infrastructure

#### `ECONOMIE` Economie / Economy

The economy and its effects on people and firms: growth, inflation and prices, wages in the private sector, jobs, companies, investment, trade, the currency and markets.

*Includes:* inflation and cost of living; companies and investors; unemployment; exchange rate; EU funds as economic investment.

*Excludes:* taxes, deficit and public spending (FISCAL_BUGET); energy prices (ENERGIE_MEDIU).

#### `FISCAL_BUGET` Fiscalitate, buget și venituri publice / Taxes, budget and public incomes

Public finances: taxes and fees, the state budget and deficit, public debt, public spending, pensions and public-sector wages, social benefits.

*Includes:* tax increases or cuts; austerity packages; pension and public salary policy; deficit and borrowing.

*Excludes:* general price levels and private wages (ECONOMIE).

#### `INFRASTRUCTURA` Infrastructură și transport / Infrastructure and transport

Physical infrastructure and transport: motorways, roads, railways, airports, public transport, construction of public works, housing and urban development.

*Includes:* motorway projects and delays; railway condition; public works contracts; urban mobility.

*Excludes:* energy infrastructure (ENERGIE_MEDIU).

#### `ENERGIE_MEDIU` Energie, mediu și climă / Energy, environment and climate

Energy supply and prices, energy companies and projects, the environment, pollution, climate policy and natural disasters as environmental issues.

*Includes:* electricity and gas prices; nuclear and gas projects; pollution and waste; climate policy and the Green Deal.

### Geopolitics and security

#### `APARARE_SECURITATE` Apărare și securitate națională / Defence and national security

Military and security matters: the army, NATO, defence spending and procurement, military bases, intelligence services, hybrid threats and security incidents such as drones entering airspace.

*Includes:* NATO presence in Romania; arms purchases; intelligence services (SRI, SIE); airspace incidents.

*Excludes:* the war in Ukraine as such (RUSIA_UCRAINA).

#### `RELATII_EXTERNE_UE` Relații externe și Uniunea Europeană / Foreign relations and the European Union

Romania's relations with other states and international organizations: the EU and its institutions, Brussels, the USA, the Republic of Moldova, diplomacy, Schengen, visas and international agreements.

*Includes:* EU decisions and institutions; relations with the USA; relations with the Republic of Moldova; Schengen and visa waiver.

*Excludes:* Russia and the war in Ukraine (RUSIA_UCRAINA); NATO as a military alliance (APARARE_SECURITATE).

#### `RUSIA_UCRAINA` Rusia și războiul din Ucraina / Russia and the war in Ukraine

Russia, its leadership and actions; the war in Ukraine, Ukraine's government and army, peace negotiations, sanctions, refugees from Ukraine and aid for Ukraine.

*Includes:* military developments; peace talks; sanctions against Russia; Romanian aid to Ukraine; Ukrainian refugees.

### Society and public services

#### `SANATATE` Sănătate / Health

The health system and public health: hospitals, doctors, the Ministry of Health, medicines, epidemics, vaccination, patients' access to care.

*Includes:* hospital conditions; vaccines and vaccination campaigns; health reforms; medicine shortages.

#### `EDUCATIE` Educație / Education

Schools, universities and education policy: teachers, students, exams, curricula, education reforms and funding.

*Includes:* baccalaureate and national exams; teacher pay and strikes; curriculum changes; university life.

#### `SOCIETATE` Societate și grupuri sociale / Society and social groups

Social conditions and groups: poverty, inequality, minorities, migration and emigration, labour migrants in Romania, pensioners, youth, rural life, social protest.

*Includes:* emigration and brain drain; foreign workers; ethnic minorities; protests and civil society.

*Excludes:* pension policy decisions (FISCAL_BUGET).

### Identity, sovereignty and values

#### `SUVERANITATE_IDENTITATE` Suveranitate și identitate națională / Sovereignty and national identity

Claims about national sovereignty, independence from foreign powers, national identity, patriotism, historical memory, the diaspora as a national community, and 'globalism' framings.

*Includes:* 'Romania is a colony' or 'foreign interests rule us' framings; patriotism and national symbols; historical figures and memory; the diaspora.

*Excludes:* concrete EU policies without a sovereignty framing (RELATII_EXTERNE_UE).

#### `RELIGIE_VALORI` Religie și valori / Religion and values

Churches and religion, and moral or cultural values: the Orthodox Church and other denominations, family, gender, abortion, LGBT rights, 'traditional values' debates.

*Includes:* the Church's positions and conduct; family and gender debates; religious education.

### Information, media and science

#### `MEDIA_INFORMARE` Media și informare / Media and information

The media and the information space: press, television, social media platforms, journalists, press freedom, censorship claims, disinformation and fact-checking.

*Includes:* press freedom; claims of censorship; social media platforms and moderation; disinformation campaigns.

#### `STIINTA_TEHNOLOGIE` Știință și tehnologie / Science and technology

Scientific research, technology and digitalization: AI, telecom, digital public services, space, research funding, scientific claims.

*Includes:* digitalization of public services; AI; research and scientific studies.

*Excludes:* medical treatment and vaccines (SANATATE).

### Culture, sport and leisure

#### `SPORT` Sport / Sport

Sport as such: competitions and results, athletes, coaches, clubs, federations and their governance, transfers, referees, fans, motorsport and e-sports.

*Includes:* matches, tournaments and results; athletes and coaches; clubs, federations, transfers; sports rules, referees and anti-doping; motorsport and Formula 1.

*Excludes:* prosecutions of sports officials (JUSTITIE_CORUPTIE); a stadium or sports hall evaluated as a public-works project (INFRASTRUCTURA).

#### `CULTURA_ARTE` Cultură și arte / Culture and the arts

Culture, the arts and entertainment: literature and publishing, music, film and series, theatre and opera, visual arts, museums and cultural institutions, festivals, TV entertainment, video games, traditions and folklore.

*Includes:* books, films, concerts, exhibitions; artists, writers, actors, directors; festivals and cultural events; museums and cultural institutions; TV shows and streaming; traditions, customs and folklore.

*Excludes:* history, archaeology and heritage (ISTORIE_PATRIMONIU); the media as the information space (MEDIA_INFORMARE); artists' private lives (VIATA_PRIVATA_CELEBRITATI); religion (RELIGIE_VALORI).

#### `ISTORIE_PATRIMONIU` Istorie și patrimoniu / History and heritage

The past as a subject: history, historical figures and events, archaeology, monuments, built and cultural heritage and its restoration.

*Includes:* historical events and figures; archaeological finds; monuments and heritage sites; restoration; military history.

*Excludes:* history used for a claim about national identity or sovereignty (SUVERANITATE_IDENTITATE).

#### `TURISM_TIMP_LIBER` Turism, gastronomie și timp liber / Tourism, food and leisure

Travel and free time: tourism and destinations, hotels and restaurants, gastronomy and wine, hobbies and collecting, gambling and betting, amusement parks and outdoor recreation.

*Includes:* destinations, holidays, hotels; gastronomy, restaurants, wine; hobbies and collecting; gambling, betting, lotteries; hiking, fishing, hunting.

*Excludes:* tourism as an economic sector in figures: revenues, jobs, GDP (ECONOMIE); transport as infrastructure (INFRASTRUCTURA).

#### `VIATA_PRIVATA_CELEBRITATI` Celebrități și viață privată / Celebrities and private life

People outside their public role: celebrities and influencers, royal families, personal and family relationships, weddings and social events, personal conduct, character and appearance.

*Includes:* celebrities and influencers; royal families; family and couple relationships; weddings and social events; a person's character, conduct or appearance.

*Excludes:* what a politician does in office (GUVERNARE) or as a party actor (POLITICA_ALEGERI).

#### `STIL_DE_VIATA_CONSUM` Stil de viață și consum / Lifestyle and consumer goods

Everyday private consumption and lifestyle: fashion and beauty, home and garden, food and diet advice, consumer products and gadgets, cars as products, pets, astrology and esoterica.

*Includes:* fashion, cosmetics, beauty; home, interior design, gardening; diet and nutrition advice; household appliances, gadgets, cars as products; pets; horoscopes and the paranormal.

*Excludes:* health care and medicine (SANATATE); prices and the cost of living (ECONOMIE).

### NONE

No category fits. Write in the comment why, or which category you would have needed.
