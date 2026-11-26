# Label scheme

The categories and polarities of the target mentions, as the analyses use them and as the annotators of the
hand-validation sample (`rona-outlets validation-sample`) label them. Generated from `config/taxonomy.json` (the
scheme of the prompts, RoNA taxonomy 3.0) and `config/other_split.json`.

The prompts' scheme has 20 categories. Its residual category `ALTELE` (Altele / Other: sport, culture,
entertainment, celebrities, lifestyle, weather) is not used in the analyses: its mentions are split into six new
categories, the ones the measuring model proposed most often, or into the existing category that fits. The
annotators therefore choose among the 25 categories below, never `ALTELE`; when none fits, write `NONE` and explain in the comment.

## How to label an item

Each row of `validation_sheet_blind.csv` gives a passage and one target (aspect term) from it.

* `category_human`: the category of public life the passage evaluates *about this target*, as an id below
  (e.g. `ECONOMIE`). Choose by the issue the text discusses, not by the kind of actor.
* `polarity_human`: how the passage presents the target:

  * `positive`: The text presents the aspect term (or the category) favourably.
  * `negative`: The text presents the aspect term (or the category) unfavourably.
  * `neutral`: The aspect term (or the category) is discussed without evaluation.

## The existing categories

### `GUVERNARE` Guvernare și administrație / Governance and public administration

*Macro-category:* Politics and governance.

How the executive and public administration govern: the Government, the Prime Minister, ministries, the Presidency acting as an institution, prefects, city halls and county councils, public agencies; their decisions, performance, appointments and conduct in office.

*Includes:* government decisions and emergency ordinances as acts of governing; ministerial performance; local administration; public-sector management and appointments.

*Excludes:* the content of a tax or budget measure (FISCAL_BUGET); party competition and elections (POLITICA_ALEGERI); court cases against officials (JUSTITIE_CORUPTIE).

### `POLITICA_ALEGERI` Politică de partid și alegeri / Party politics and elections

*Macro-category:* Politics and governance.

Political competition: parties, coalitions, political leaders as party actors, campaigns, candidates, polls, elections and electoral processes.

*Includes:* coalition negotiations; party leadership disputes; campaigns and candidates; election organization and results; polls.

*Excludes:* what a governing politician does in office (GUVERNARE); laws voted in Parliament (PARLAMENT_LEGISLATIE).

### `PARLAMENT_LEGISLATIE` Parlament și legislație / Parliament and legislation

*Macro-category:* Politics and governance.

The legislative process and its actors: Parliament, MPs and senators as legislators, draft laws, votes, motions of censure, the Constitution and constitutional review of laws.

*Includes:* draft laws and amendments; parliamentary votes; motions; Constitutional Court rulings on laws.

*Excludes:* the policy domain a law regulates when the text evaluates the policy itself (use that domain).

### `JUSTITIE_CORUPTIE` Justiție, stat de drept și corupție / Justice, rule of law and corruption

*Macro-category:* Justice and public order.

The judicial system and the fight against crime by officials: courts, prosecutors (DNA, DIICOT, Parchetul General), judges, investigations, indictments, convictions, corruption and abuse of office.

*Includes:* corruption investigations and trials; independence and conduct of magistrates; justice laws; prosecutions of public figures.

*Excludes:* ordinary street crime and police work (ORDINE_PUBLICA).

### `ECONOMIE` Economie / Economy

*Macro-category:* Economy, public finance and infrastructure.

The economy and its effects on people and firms: growth, inflation and prices, wages in the private sector, jobs, companies, investment, trade, the currency and markets.

*Includes:* inflation and cost of living; companies and investors; unemployment; exchange rate; EU funds as economic investment.

*Excludes:* taxes, deficit and public spending (FISCAL_BUGET); energy prices (ENERGIE_MEDIU).

### `FISCAL_BUGET` Fiscalitate, buget și venituri publice / Taxes, budget and public incomes

*Macro-category:* Economy, public finance and infrastructure.

Public finances: taxes and fees, the state budget and deficit, public debt, public spending, pensions and public-sector wages, social benefits.

*Includes:* tax increases or cuts; austerity packages; pension and public salary policy; deficit and borrowing.

*Excludes:* general price levels and private wages (ECONOMIE).

### `SANATATE` Sănătate / Health

*Macro-category:* Society and public services.

The health system and public health: hospitals, doctors, the Ministry of Health, medicines, epidemics, vaccination, patients' access to care.

*Includes:* hospital conditions; vaccines and vaccination campaigns; health reforms; medicine shortages.

### `EDUCATIE` Educație / Education

*Macro-category:* Society and public services.

Schools, universities and education policy: teachers, students, exams, curricula, education reforms and funding.

*Includes:* baccalaureate and national exams; teacher pay and strikes; curriculum changes; university life.

### `INFRASTRUCTURA` Infrastructură și transport / Infrastructure and transport

*Macro-category:* Economy, public finance and infrastructure.

Physical infrastructure and transport: motorways, roads, railways, airports, public transport, construction of public works, housing and urban development.

*Includes:* motorway projects and delays; railway condition; public works contracts; urban mobility.

*Excludes:* energy infrastructure (ENERGIE_MEDIU).

### `ENERGIE_MEDIU` Energie, mediu și climă / Energy, environment and climate

*Macro-category:* Economy, public finance and infrastructure.

Energy supply and prices, energy companies and projects, the environment, pollution, climate policy and natural disasters as environmental issues.

*Includes:* electricity and gas prices; nuclear and gas projects; pollution and waste; climate policy and the Green Deal.

### `APARARE_SECURITATE` Apărare și securitate națională / Defence and national security

*Macro-category:* Geopolitics and security.

Military and security matters: the army, NATO, defence spending and procurement, military bases, intelligence services, hybrid threats and security incidents such as drones entering airspace.

*Includes:* NATO presence in Romania; arms purchases; intelligence services (SRI, SIE); airspace incidents.

*Excludes:* the war in Ukraine as such (RUSIA_UCRAINA).

### `RELATII_EXTERNE_UE` Relații externe și Uniunea Europeană / Foreign relations and the European Union

*Macro-category:* Geopolitics and security.

Romania's relations with other states and international organizations: the EU and its institutions, Brussels, the USA, the Republic of Moldova, diplomacy, Schengen, visas and international agreements.

*Includes:* EU decisions and institutions; relations with the USA; relations with the Republic of Moldova; Schengen and visa waiver.

*Excludes:* Russia and the war in Ukraine (RUSIA_UCRAINA); NATO as a military alliance (APARARE_SECURITATE).

### `RUSIA_UCRAINA` Rusia și războiul din Ucraina / Russia and the war in Ukraine

*Macro-category:* Geopolitics and security.

Russia, its leadership and actions; the war in Ukraine, Ukraine's government and army, peace negotiations, sanctions, refugees from Ukraine and aid for Ukraine.

*Includes:* military developments; peace talks; sanctions against Russia; Romanian aid to Ukraine; Ukrainian refugees.

### `SUVERANITATE_IDENTITATE` Suveranitate și identitate națională / Sovereignty and national identity

*Macro-category:* Identity, sovereignty and values.

Claims about national sovereignty, independence from foreign powers, national identity, patriotism, historical memory, the diaspora as a national community, and 'globalism' framings.

*Includes:* 'Romania is a colony' or 'foreign interests rule us' framings; patriotism and national symbols; historical figures and memory; the diaspora.

*Excludes:* concrete EU policies without a sovereignty framing (RELATII_EXTERNE_UE).

### `RELIGIE_VALORI` Religie și valori / Religion and values

*Macro-category:* Identity, sovereignty and values.

Churches and religion, and moral or cultural values: the Orthodox Church and other denominations, family, gender, abortion, LGBT rights, 'traditional values' debates.

*Includes:* the Church's positions and conduct; family and gender debates; religious education.

### `SOCIETATE` Societate și grupuri sociale / Society and social groups

*Macro-category:* Society and public services.

Social conditions and groups: poverty, inequality, minorities, migration and emigration, labour migrants in Romania, pensioners, youth, rural life, social protest.

*Includes:* emigration and brain drain; foreign workers; ethnic minorities; protests and civil society.

*Excludes:* pension policy decisions (FISCAL_BUGET).

### `ORDINE_PUBLICA` Ordine publică și siguranță / Public order and safety

*Macro-category:* Justice and public order.

Crime, police, gendarmerie, emergency services, accidents, fires and emergency response; the safety of citizens in everyday life.

*Includes:* police interventions; crime reports; emergency services' response (ISU, SMURD); road safety.

*Excludes:* crime by public officials (JUSTITIE_CORUPTIE).

### `MEDIA_INFORMARE` Media și informare / Media and information

*Macro-category:* Information, media and science.

The media and the information space: press, television, social media platforms, journalists, press freedom, censorship claims, disinformation and fact-checking.

*Includes:* press freedom; claims of censorship; social media platforms and moderation; disinformation campaigns.

### `STIINTA_TEHNOLOGIE` Știință și tehnologie / Science and technology

*Macro-category:* Information, media and science.

Scientific research, technology and digitalization: AI, telecom, digital public services, space, research funding, scientific claims.

*Includes:* digitalization of public services; AI; research and scientific studies.

*Excludes:* medical treatment and vaccines (SANATATE).

## The new categories (the split of ALTELE)

Use them for aspects outside public affairs. When the passage evaluates the public-policy side of such a topic,
use the existing category instead (tourism revenue -> `ECONOMIE`, a heat wave -> `ENERGIE_MEDIU`, a stadium
built with public money -> `INFRASTRUCTURA`).

### `SPORT` Sport / Sport (new)

*Macro-category:* Culture, sport and leisure.

Sport as such: competitions and results, athletes, coaches, clubs, federations and their governance, transfers, referees, fans, motorsport and e-sports.

*Includes:* matches, tournaments and results; athletes and coaches; clubs, federations, transfers; sports rules, referees and anti-doping; motorsport and Formula 1.

*Excludes:* prosecutions of sports officials (JUSTITIE_CORUPTIE); a stadium or sports hall evaluated as a public-works project (INFRASTRUCTURA).

### `CULTURA_ARTE` Cultură și arte / Culture and the arts (new)

*Macro-category:* Culture, sport and leisure.

Culture, the arts and entertainment: literature and publishing, music, film and series, theatre and opera, visual arts, museums and cultural institutions, festivals, TV entertainment, video games, traditions and folklore.

*Includes:* books, films, concerts, exhibitions; artists, writers, actors, directors; festivals and cultural events; museums and cultural institutions; TV shows and streaming; traditions, customs and folklore.

*Excludes:* history, archaeology and heritage (ISTORIE_PATRIMONIU); the media as the information space (MEDIA_INFORMARE); artists' private lives (VIATA_PRIVATA_CELEBRITATI); religion (RELIGIE_VALORI).

### `ISTORIE_PATRIMONIU` Istorie și patrimoniu / History and heritage (new)

*Macro-category:* Culture, sport and leisure.

The past as a subject: history, historical figures and events, archaeology, monuments, built and cultural heritage and its restoration.

*Includes:* historical events and figures; archaeological finds; monuments and heritage sites; restoration; military history.

*Excludes:* history used for a claim about national identity or sovereignty (SUVERANITATE_IDENTITATE).

### `TURISM_TIMP_LIBER` Turism, gastronomie și timp liber / Tourism, food and leisure (new)

*Macro-category:* Culture, sport and leisure.

Travel and free time: tourism and destinations, hotels and restaurants, gastronomy and wine, hobbies and collecting, gambling and betting, amusement parks and outdoor recreation.

*Includes:* destinations, holidays, hotels; gastronomy, restaurants, wine; hobbies and collecting; gambling, betting, lotteries; hiking, fishing, hunting.

*Excludes:* tourism as an economic sector in figures: revenues, jobs, GDP (ECONOMIE); transport as infrastructure (INFRASTRUCTURA).

### `VIATA_PRIVATA_CELEBRITATI` Celebrități și viață privată / Celebrities and private life (new)

*Macro-category:* Culture, sport and leisure.

People outside their public role: celebrities and influencers, royal families, personal and family relationships, weddings and social events, personal conduct, character and appearance.

*Includes:* celebrities and influencers; royal families; family and couple relationships; weddings and social events; a person's character, conduct or appearance.

*Excludes:* what a politician does in office (GUVERNARE) or as a party actor (POLITICA_ALEGERI).

### `STIL_DE_VIATA_CONSUM` Stil de viață și consum / Lifestyle and consumer goods (new)

*Macro-category:* Culture, sport and leisure.

Everyday private consumption and lifestyle: fashion and beauty, home and garden, food and diet advice, consumer products and gadgets, cars as products, pets, astrology and esoterica.

*Includes:* fashion, cosmetics, beauty; home, interior design, gardening; diet and nutrition advice; household appliances, gadgets, cars as products; pets; horoscopes and the paranormal.

*Excludes:* health care and medicine (SANATATE); prices and the cost of living (ECONOMIE).
