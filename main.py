from  ragEmbeded import encoding,cosine_similarity,retieveQueryEncoding,askllm

def main():
    documents=[
    "Employees receive 20 annual paid leaves.",
    "Employees receive 12 sick leaves annually.",
    "Employees receive 15 days of paternity leave.",
    "Employees receive 26 weeks of maternity leave, subject to applicable eligibility rules.",
    "Employees can work from home 2 days per week with manager approval.",
    "Employees can claim up to ₹1,500 monthly for internet expenses with valid bills.",
    "Employees must serve a 60-day notice period after resignation.",
    "Employees receive medical insurance coverage of ₹5 lakh annually.",
    "Employees must obtain manager approval before taking planned leave.",
    "Employees receive an annual performance bonus based on company and individual performance."
]
    documentEncoded=encoding(documents)
    #print(result)
    userquery=input("Hey I am your office assistant.Please type your query : ")
    userqueryEncoded=encoding(userquery)
    #print(userqueryEncoded)
    score,context=retieveQueryEncoding(userqueryEncoded,documentEncoded,documents)
    finalAnswer=askllm(userquery,context)
    print(finalAnswer)
    #print(result[0])

if __name__=="__main__":
    main()