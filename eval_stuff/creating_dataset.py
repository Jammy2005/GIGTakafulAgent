import json
from agent import graph
import time

# with open("eval_stuff/questions.json", "r", encoding="utf-8") as f:
#     data = json.load(f)

# for idx, entry in enumerate(data, start=1):
#     # print(question)
#     start = time.time()
#     response = graph.invoke({"messages":entry["question"]})
#     end = time.time()
#     print(f"processed question {idx}")
#     elapsed = end - start
#     answer = response["messages"][-1].content
    
#     with open("eval_stuff/answers.txt", "a", encoding="utf-8") as f:
#         f.write(f"Answer: {idx}\n")
#         f.write(f"{answer}\n")
    
#     print(f"written annwer {idx}")

#     with open("eval_stuff/time.txt", "a", encoding="utf-8") as f:
#         # f.write(f"{elapsed}\n")
#         f.write(f"{elapsed:.4f}\n")
        
#     print(f"timed question {idx}")
        
        
    
    
    
    
# response = graph.invoke({"messages":"Mention all Insurance services by the company."})
# print(response["messages"][-1].content)


# q22 22 25

#What is the maximum prescription food benefit in Pet Care Plus? 22
# What is the cremation benefit in Pet Care Plus? 24
# How many consultation visits are allowed in Pet Care Plus? 25 
#شكثر مبلغ المكافأة لإسترجاع الحيوان بكرت بلس للرعاية؟" 


start = time.time()
response = graph.invoke({"messages":"شكثر مبلغ المكافأة لإسترجاع الحيوان بكرت بلس للرعاية؟"})
end = time.time()
elapsed = end - start
answer = response["messages"][-1].content
print(answer)
print(elapsed)
