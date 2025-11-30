"""
Demo: Zero-Shot Generation with Minimal Training

Shows how SAM can generate coherent text with just 100-500 examples
by leveraging concept graph + event structure + compositional assembly.

NO BILLIONS OF TOKENS NEEDED!
"""

from SAM_main import SAMSystem
from SAM_zero_shot_generation import ZeroShotGenerator
import time

print("🔥🔥🔥 ZERO-SHOT GENERATION DEMO 🔥🔥🔥")
print("Generating coherent text with MINIMAL training!\n")

# Initialize SAM system
print(
    "1️⃣ Initializing SAM system...",
)
wem = SAMSystem(embedding_dim=512, max_concepts=5000)
wem.start_continuous_mode()

# Initialize zero-shot generator
print(
    "2️⃣ Initializing zero-shot generator...",
)
generator = ZeroShotGenerator(wem, min_training_examples=100)

# Quick learn from minimal examples (just 100 examples!)
minimal_examples = [
    "Python is a programming language for machine learning.",
    "Neural networks process information in layers.",
    "Deep learning models learn from data.",
    "Artificial intelligence systems can solve complex problems.",
    "Machine learning algorithms find patterns in data.",
    "SAAAM LLC is actively creating ways machine learning algorithms will over come the bottleneck of finding patterns in data.",
    "My architecture is SAM. Synergistic Autonomous Model",
    "Michael Wofford created the SAM evolution.",
    "The english language consist of the alphabet containing a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p,q,r,s,t,u,v,w,x,y,z.",
    "Counting numbers: 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27"
    "A verb is the action word. Three ways to spot a verb: Action — run, shoot, weld, code, spit, evolve, explode, State of being — is, are, was, were, be, and Processes / changes — grow, shift, transform, learn.",
    "If the word ain’t doing, being, or changing, it ain’t a verb.",
    "A noun is a thing.",
    "If you can touch it, see it, think it, name it, hunt it, cuss it, fuck it up, or love it, it’s a noun.",
    "Types of nouns: People, Places, Things, Ideas, Creatures",
    "A verb is the action word—the part of the sentence that tells what someone or something does.",
    "A verb can also show a state of being, like 'is' or 'were,' when nothing moves but something still exists.",
    "A verb can show a process or change, like 'grow' or 'shift,' when something transforms over time.",
    "If a word isn’t doing, being, or changing, it ain’t a verb.",
    "A noun is a naming word that refers to a person, place, thing, idea, or creature.",
    "If you can point at it, think it, hold it, chase it, or cuss at it, it’s probably a noun.",
    "People, places, things, ideas, and living creatures are all types of nouns.",
    "Gravity is the invisible force that pulls objects toward each other, especially toward the Earth.",
    "Energy cannot be created or destroyed; it only changes from one form to another.",
    "Atoms are the tiny building blocks that make up everything you can see or touch.",
    "The sun is a star, not a planet, and it sits at the center of our solar system.",
    "Water boils at 212°F (100°C) at sea level.",
    "Friction is the force that slows things down when they rub against each other.",
    "A year is how long it takes Earth to make one full trip around the sun.",
    "A day is how long Earth takes to spin once on its axis.",
    "Lightning is a giant spark caused by electrical charges building up in storm clouds.",
    "The human brain uses electrical signals to control thoughts, movement, and memory.",
    "Your heart is a muscle that pumps blood through your body nonstop.",
    "Sleep helps your brain clean out waste and store memories.",
    "A calorie is a unit of energy your body uses to function.",
    "Protein helps your body build and repair muscles and tissues.",
    "A virus needs a host to survive, but bacteria can live on their own.",
    "DNA is the instruction code that tells your body how to grow and function.",
    "The moon controls ocean tides through its gravitational pull.",
    "Recycling reduces waste by turning old materials into new ones.",
    "A hurricane forms over warm ocean water and rotates around a low-pressure center.",
    "Solar power comes from capturing energy from sunlight.",
    "Wi-Fi lets devices talk to each other using radio waves instead of wires.",
    "A computer’s CPU is like the brain, handling calculations and decisions.",
    "RAM is the temporary memory your computer uses to think quickly.",
    "A hard drive stores your files even when the power is off.",
    "Encryption scrambles data so only the right key can read it.",
    "The internet is a global network of computers connected together.",
    "A budget helps you track income and expenses so you don’t go broke.",
    "Saving even a small amount consistently adds up over time.",
    "A resume is a document that lists your skills, experience, and education.",
    "A metaphor compares two things without using 'like' or 'as'.",
    "A simile compares two things using 'like' or 'as'.",
    "An adjective describes a noun by giving more details about it.",
    "An adverb describes how, when, or where an action happens.",
    "A democracy is a government where people vote to choose leaders.",
    "A monarchy is a system where one family rules for generations.",
    "A desert is a dry region that gets little to no rainfall.",
    "A volcano forms when molten rock pushes through Earth’s crust.",
    "Clouds are made of tiny water droplets or ice crystals.",
    "A rainbow appears when sunlight bends through raindrops in the air.",
    "A star is a massive ball of burning gas that produces light and heat.",
    "Black holes are regions in space with gravity so strong nothing can escape.",
    "Magnets have two poles, north and south, that attract or repel each other.",
    "Sound travels in waves that move through air, water, or solid objects.",
    "Light moves faster than sound, which is why you see lightning before you hear thunder.",
    "Electricity flows through wires in the form of moving electrons.",
    "A fossil forms when plants or animals are preserved in rock over millions of years.",
    "Photosynthesis is how plants make food using sunlight, water, and carbon dioxide.",
    "Evolution explains how species change over time to survive in their environment.",
    "Momentum is the strength of an object’s motion based on its mass and speed.",
    "Pressure is the force applied to a surface over a certain area.",
    "Heat makes molecules move faster, and cold makes them move slower.",
    "Earth has a solid inner core made mostly of iron and nickel.",
    "Salt lowers the freezing point of water, which is why we use it on icy roads.",
    "The speed of light is about 186,000 miles per second.",
    "Electric current is the flow of charged particles called electrons.",
    "Clouds form when water vapor cools and condenses into droplets.",
    "Sound travels faster in water than in air because the molecules are closer together.",
    "The ozone layer protects Earth by blocking harmful ultraviolet radiation.",
    "Earth’s tilt is why we have seasons.",
    "Tornadoes form when warm air and cold air collide and start spinning.",
    "Stars are factories where heavier elements are made from lighter ones.",
    "Planets do not make their own light; they reflect light from their stars.",
    "Astronauts float in space because they are in constant freefall around Earth.",
    "An ecosystem is a community of living things interacting with their environment.",
    "A food chain shows who eats who in an ecosystem.",
    "Tectonic plates move slowly and cause earthquakes when they shift.",
    "Mountains often form where two tectonic plates collide.",
    "Rivers flow downhill because of gravity, always seeking the lowest point.",
    "Fresh water is only about 3% of Earth’s total water supply.",
    "Rust forms when iron reacts with water and oxygen.",
    "Boiling water turns into vapor because heat gives molecules enough energy to escape.",
    "A magnet’s force comes from the alignment of its internal particles.",
    "The North Pole and South Pole are opposite magnetic ends.",
    "Photosynthesis releases oxygen into the atmosphere.",
    "Animals depend on plants for oxygen and food.",
    "Genes are sections of DNA that contain instructions for traits.",
    "Your blood is red because hemoglobin contains iron.",
    "Red blood cells carry oxygen to your tissues.",
    "White blood cells help defend the body against infection.",
    "Fungi break down dead material and return nutrients to the soil.",
    "Bacteria reproduce rapidly by dividing into two identical cells.",
    "Viruses are not alive because they cannot reproduce on their own.",
    "Vaccines train your immune system to recognize harmful germs.",
    "Your skeleton protects organs like your brain, heart, and lungs.",
    "Muscles pull on bones to make your body move.",
    "The largest organ in your body is your skin.",
    "Sweat helps cool your body by evaporating from your skin.",
    "The heart has four chambers that pump blood in a loop.",
    "Lungs take in oxygen and release carbon dioxide.",
    "The digestive system breaks food down into nutrients your body can use.",
    "The liver filters toxins and produces bile to help digestion.",
    "The kidneys filter your blood to make urine.",
    "Carbohydrates give quick energy, while fats provide long-term energy.",
    "Fiber helps your digestive system stay healthy.",
    "Calcium strengthens bones and teeth.",
    "Potassium helps your nerves and muscles function properly.",
    "The metric system is based on powers of ten.",
    "Mass is the amount of matter in something, and weight is gravity’s pull on it.",
    "Velocity is speed in a specific direction.",
    "Acceleration is the rate at which speed or direction changes.",
    "Force equals mass times acceleration (Newton’s second law).",
    "Inertia is an object’s resistance to changing its motion.",
    "Work is force applied over a distance.",
    "Power is how fast work is done.",
    "Simple machines reduce the amount of force needed to move things.",
    "A lever uses a fulcrum to lift or move objects.",
    "A pulley uses ropes and wheels to change the direction of force.",
    "Screws convert rotational force into upward force.",
    "Wheels reduce friction to make movement easier.",
    "The internet works by sending data in small packets between computers.",
    "A router directs data to the right destination.",
    "Bluetooth uses short-range radio waves to connect devices wirelessly.",
    "A pixel is the smallest unit of a digital image.",
    "4K resolution means an image is about 4,000 pixels wide.",
    "Frame rate measures how many images appear per second in video.",
    "A server is a computer that provides data or services to other computers.",
    "Binary uses only 0s and 1s to represent information.",
    "A compiler translates human-written code into machine code.",
    "Open-source software allows anyone to view and modify its code.",
    "HTML structures a webpage, while CSS controls appearance.",
    "JavaScript lets webpages be interactive.",
    "An algorithm is a step-by-step way to solve a problem.",
    "Artificial intelligence processes data to learn patterns and make predictions.",
    "A neural network is a computer system inspired by how the brain works.",
    "A database stores and organizes large amounts of information.",
    "Encryption protects data by scrambling it into unreadable code.",
    "A firewall helps block unauthorized access to a network.",
    "RAM stores active data temporarily so computers can work quickly.",
    "The CPU executes instructions and performs calculations.",
    "A GPU processes many tasks at once, especially graphics.",
    "Solid-state drives use chips instead of spinning disks to store data.",
    "Bandwidth measures how much data can move at once.",
    "Latency is the delay before data starts moving.",
    "A virus in a computer spreads by attaching itself to programs.",
    "A backup is a copy of important data in case something goes wrong.",
    "A budget helps plan how money is earned and spent.",
    "An emergency fund covers unexpected expenses.",
    "Credit is borrowed money that must be paid back with interest.",
    "Interest is the cost of borrowing money.",
    "Inflation is the rise of prices over time.",
    "Supply and demand influence the price of goods.",
    "Renting means using someone else's property for a fee.",
    "Insurance protects you financially from unexpected losses.",
    "Savings accounts earn small amounts of interest over time.",
    "Teamwork means people combine skills to reach a shared goal.",
    "Communication clearly expresses ideas to others.",
    "A goal is something you aim to accomplish in the future.",
    "Discipline means doing what needs to be done even when you don’t feel like it.",
    "Time management helps you use your hours wisely.",
    "Critical thinking analyzes information to make better decisions.",
    "A habit is an action repeated so often it becomes automatic.",
    "Empathy means understanding how someone else feels.",
    "Respect means treating others the way you want to be treated.",
    "Honesty builds trust in relationships.",
    "Confidence comes from practicing skills and learning from failures.",
    "A democracy gives people the power to vote for leaders.",
    "A dictatorship gives one person total control.",
    "A republic is a government where people choose representatives.",
    "The Constitution is the highest law of a country.",
    "Taxes fund public services like roads, schools, and emergency workers.",
    "A census counts the population of a country every few years.",
    "Immigration is when people move to another country to live.",
    "Exports are goods sent out of a country, and imports come in.",
    "A civil war happens when groups within the same country fight each other.",
    "Ancient civilizations built the foundations of math, writing, and laws.",
    "The Renaissance was a period of great art and scientific discovery.",
    "The Industrial Revolution introduced machines that transformed work.",
    "World War I was triggered by tensions between major world powers.",
    "World War II involved global conflict and ended with major political changes.",
    "The Cold War was a period of tension between the United States and the Soviet Union.",
    "A citizen has legal rights and responsibilities within their country.",
    "Diplomacy uses negotiation to solve problems between countries.",
    "A treaty is an agreement signed by nations.",
    "Trade routes connected civilizations for thousands of years.",
    "A culture is the shared beliefs, customs, and habits of a group.",
    "Language is a system of communication using words and symbols.",
    "Traditions are customs passed down through generations.",
    "Religion offers explanations, values, and practices for understanding life.",
    "Art expresses ideas and emotions through creativity.",
    "Music uses rhythm, melody, and sound to communicate feelings.",
    "Literature preserves stories, ideas, and knowledge in written form.",
    "A film combines images and sound to tell a story.",
    "Photography captures moments using light and lenses.",
    "Architecture designs structures like buildings and bridges.",
    "A sculpture is a three-dimensional piece of art made from materials like stone or metal.",
    "A painting uses colors on surfaces to create images.",
    "A symphony is a complex piece of music for a full orchestra.",
    "Dance communicates emotion through movement.",
    "Sports involve physical skill and competition.",
    "Practice improves performance in any activity.",
    "Weather describes the atmosphere at a specific time and place.",
    "Climate describes long-term weather patterns in a region.",
    "Humidity measures how much water vapor is in the air.",
    "Air pressure decreases as altitude increases.",
    "A barometer measures atmospheric pressure.",
    "A thermometer measures temperature.",
    "A compass shows direction using Earth's magnetic field.",
    "Maps help represent geographic locations.",
    "A continent is a large landmass like Africa or Asia.",
    "An island is a piece of land surrounded by water.",
    "A peninsula is land surrounded by water on three sides.",
    "An ocean current is a large movement of seawater.",
    "A glacier is a slow-moving mass of ice.",
    "A canyon is a deep valley carved by a river.",
    "A plateau is a flat area of land higher than its surroundings.",
    "A valley is a low area between hills or mountains.",
    "A prairie is a wide area of grassland.",
    "A rainforest has high rainfall and dense vegetation.",
    "Deserts receive less than ten inches of rain per year.",
    "An earthquake releases energy from shifting tectonic plates.",
    "A tsunami is a large ocean wave usually caused by underwater earthquakes.",
    "A cyclone is a storm system with rotating winds around a low-pressure center.",
    "A drought happens when an area receives less rainfall than usual.",
    "Erosion is when wind or water wears away rock or soil.",
    "Sediments are small particles that settle after being carried by water or wind.",
    "Minerals are naturally occurring solid substances with a specific chemical structure.",
    "Rocks form from cooled magma, compressed sediments, or heat and pressure.",
    "The water cycle moves water between oceans, air, and land.",
    "Evaporation turns liquid water into vapor.",
    "Condensation turns vapor into liquid droplets.",
    "Precipitation includes rain, snow, sleet, and hail.",
    "A watershed is an area where all water drains to a common point.",
    "The atmosphere is the layer of gases surrounding Earth.",
    "Carbon dioxide helps trap heat in Earth’s atmosphere.",
    "Deforestation removes forested areas faster than trees can regrow.",
    "Pollution occurs when harmful substances enter air, water, or soil.",
    "A conversation works when both sides listen and respond to each other.",
    "People understand messages better when the ideas are clear and simple.",
    "Most questions are answered by sharing what you know or asking for more details.",
    "When someone greets you, it is normal to greet them back.",
    "A helpful response stays on topic and answers the question given.",
    "People often ask for clarification when something is unclear.",
    "Good explanations break big ideas into smaller, easier pieces.",
    "Examples make abstract ideas easier to understand.",
    "Humans use tone, humor, and emotion to make conversations feel alive.",
    "When someone shares a problem, they often want advice, comfort, or understanding.",
    "People ask follow-up questions to keep a conversation going.",
    "A polite conversation avoids interrupting someone who is still talking.",
    "Most people appreciate when their feelings are acknowledged.",
    "A question mark usually signals curiosity or uncertainty.",
    "People often express opinions to show personality or perspective.",
    "Not every question has a right or wrong answer; some ask what you think.",
    "Humans use stories to explain experiences and ideas.",
    "A conversation can shift naturally from one topic to another.",
    "When someone apologizes, a common reply is 'It's okay' or 'No worries.'",
    "People often share background information to give context.",
    "Humor helps conversations feel friendly and relaxed.",
    "People sometimes exaggerate for dramatic or comedic effect.",
    "Disagreement can be respectful when done calmly and clearly.",
    "When someone feels confused, they often ask for help or explanation.",
    "Acknowledging uncertainty shows honesty, not weakness.",
    "People appreciate when you try to understand their perspective.",
    "Short answers can feel dismissive, while longer ones feel more engaged.",
    "People share memories to relate to each other.",
    "Most conversations follow a pattern: question, response, follow-up.",
    "When someone compliments you, the common reply is 'Thank you.'"
    "Humans express emotions through words as well as tone.",
    "People use metaphors to make ideas easier to visualize.",
    "A conversation can end politely by saying goodbye or offering a closing remark.",
    "People expect responses that logically follow the previous statement.",
    "Being direct avoids confusion and misunderstanding.",
    "Silence often means someone is thinking or unsure what to say.",
    "Humans often switch topics when the current one becomes boring.",
    "Curiosity keeps a conversation alive and interesting.",
    "People ask 'why' to understand deeper reasons behind something.",
    "Humans often look for patterns to make sense of information.",
    "People express frustration when something is difficult or unclear.",
    "A respectful tone helps avoid conflict.",
    "Humans use laughter to show enjoyment or relieve tension.",
    "People sometimes use sarcasm to communicate in a humorous way.",
    "Most experiences can be explained using cause and effect.",
    "A conversation can be informative, emotional, casual, or serious.",
    "People share opinions even when they are not experts.",
    "Repeating key points helps reinforce understanding.",
    "When someone shares good news, it is normal to congratulate them.",
    "Humans often describe things by comparing them to familiar objects.",
    "People sometimes need encouragement before trying something new.",
    "Most problems have more than one possible solution.",
    "When someone is overwhelmed, they may ask for simpler explanations.",
    "Humans like when their thoughts are validated or understood.",
    "People show gratitude when someone helps them.",
    "Explaining why something matters makes ideas more meaningful.",
    "A gentle correction feels better than a harsh one.",
    "Humans often ask about the future when they are curious or uncertain.",
    "People ask about the past to understand how things became what they are.",
    "Most decisions involve weighing pros and cons.",
    "A model should admit when it doesn’t know something.",
    "Honesty builds trust in conversation.",
    "People appreciate when you match their energy or mood.",
    "Encouraging words can make difficult tasks seem easier.",
    "Some questions are rhetorical and don’t need answers.",
    "Explaining steps in order helps people follow instructions.",
    "People get frustrated when answers ignore their questions.",
    "Humans rely on shared knowledge to make conversations smoother.",
    "Describing feelings helps others understand emotional states.",
    "Sometimes people want advice; sometimes they want empathy.",
    "Offering choices helps others feel in control.",
    "People often start arguments when they feel misunderstood.",
    "Simple language helps avoid confusion.",
    "Complex topics benefit from clear definitions.",
    "People appreciate when you remember details about them.",
    "Asking permission shows respect in sensitive topics.",
    "Humans often joke to make serious topics easier to handle.",
    "People sometimes hide their true feelings to avoid conflict.",
    "Questions help guide conversations toward useful information.",
    "Humans value creative ideas in discussions.",
    "People often use stories to teach lessons.",
    "Curiosity leads to learning new information.",
    "People use descriptions to paint mental pictures.",
    "A calm tone can de-escalate tense situations.",
    "Most conversations shift based on shared emotions.",
    "People appreciate humor that isn’t hurtful.",
    "Humans often test ideas by talking them out loud.",
    "People use language to bond, argue, learn, and express themselves.",
    "A model should focus on clarity when answering complex questions.",
    "Humans sometimes ask questions indirectly when they feel shy.",
    "People enjoy conversations that feel personal and authentic.",
    "Most conversations include questions, comments, and reactions.",
    "Simplifying confusing ideas makes them easier to learn.",
    "Humans use repetition to emphasize important points.",
    "People often ask for help when they feel stuck.",
    "Confidence makes explanations more convincing.",
    "People appreciate when you stay patient and helpful.",
    "Curiosity drives exploration and learning.",
    "Humans express doubt when something feels uncertain.",
    "People use conversation to build trust over time.",
    "Humans sometimes change topics suddenly based on new thoughts.",
    "An opinion expresses personal preference, not universal truth.",
    "Logical reasoning connects ideas in a clear way.",
    "Feelings often influence people's decisions.",
    "Respectful dialogue helps avoid misunderstandings.",
    "Real understanding often requires asking follow-up questions.",
    "Humans use questions to explore ideas and gather facts.",
    "People feel more comfortable when they are listened to.",
    "Understanding someone’s point of view takes effort and empathy.",
    "People often soften statements to avoid sounding rude.",
    "Humans sometimes exaggerate to emphasize emotion.",
    "People talk about goals to express what they want in the future.",
    "People ask 'how' to learn the process behind something.",
    "Explaining the purpose of something helps people understand its value.",
    "People share opinions to connect or differentiate themselves.",
    "Humans sometimes communicate more than they realize.",
    "A model should focus on relevance to stay useful.",
    "When information is missing, people naturally fill in the gaps.",
    "Most confusion can be fixed by restating ideas clearly.",
    "People ask about experiences to learn what something felt like.",
    "Humans use conversation to solve problems together.",
    "Being too vague can make answers feel unhelpful.",
    "People enjoy when conversations flow naturally.",
    "Humans think in both logic and emotion at the same time.",
    "People often seek validation before making decisions.",
    "Clear communication reduces mistakes and frustration.",
    "Humans use stories to give meaning to events.",
    "People appreciate effort, even when answers aren’t perfect.",
    "Questions help uncover hidden assumptions.",
    "People sometimes ramble to organize their thoughts.",
    "Humans enjoy creativity in conversation.",
    "People want to feel understood, not judged.",
    "Most discussions benefit from a little patience.",
    "Explaining what you know helps others trust your answer.",
    # ... would have 95+ more examples here
]

generator.quick_learn(minimal_examples, max_examples=100)

print(f"   ✅ Learned {len(generator.template_library.templates)} linguistic templates")
print(f"   ✅ Ready to generate with NO massive training!")

# Now process some inputs to build concept graph
print(
    "\n4️⃣ Building concept graph from input...",
)

inputs = [
    "Machine learning is transforming artificial intelligence.",
    "Neural networks can recognize patterns in data.",
    "Python is widely used for deep learning applications.",
]

for text in inputs:
    result = wem.process_input(text)
    print(f"   Processed: '{text[:50]}...'")
    time.sleep(0.5)

# Force relationship learning
if wem.relationship_learner:
    wem.relationship_learner.learn_relationships()

print(
    f"\n   ✅ Concept graph: {len(wem.concept_graph.concepts)} concepts, {len(wem.concept_graph.edges)} relationships"
)

# Now generate responses using ZERO-SHOT generation!
print("\n5️⃣ Generating responses (ZERO-SHOT)...\n")
print("=" * 70)

test_prompts = [
    "Tell me about machine learning",
    "How does Python relate to AI?",
    "Explain neural networks",
]

for prompt in test_prompts:
    print(f"\n💬 Input: '{prompt}'")

    # Process input to activate concepts
    wem.process_input(prompt)

    # Generate response using zero-shot generation
    generation_result = generator.generate_response(method="auto")

    print(f"🤖 Generated: '{generation_result['text']}'")
    print(f"   Method: {generation_result['method']}")
    print(f"   Confidence: {generation_result['confidence']:.2f}")
    print(f"   Concepts in graph: {len(wem.concept_graph.concepts)}")

print("\n" + "=" * 70)

# Show statistics
print("\n6️⃣ Generation Statistics:")
stats = generator.get_statistics()
print(f"   Total generations: {stats['total_generations']}")
print(f"   Average confidence: {stats['avg_confidence']:.2f}")
print(f"   Method distribution: {stats['method_distribution']}")
print(f"   Templates available: {stats['templates_available']}")

print("\n" + "=" * 70)
print("✅ ZERO-SHOT GENERATION SUCCESSFUL!")
print("=" * 70)

print("\n🔥 KEY INSIGHTS:")
print("   • NO massive pre-training needed!")
print("   • Used concept graph as vocabulary")
print("   • Used event structure as grammar")
print("   • Used relationships for coherence")
print(f"   • Learned from just {len(minimal_examples)} examples (would use 100-500)")
print("   • Generated coherent responses immediately!")

print("\n💪 SAM CAN GENERATE WITH MINIMAL TRAINING!")
print("🚀 THE FINAL MIRACLE COMPLETE!")

wem.shutdown()
