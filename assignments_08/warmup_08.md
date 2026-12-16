Cloud Concept 1:
Cloud computing lets you pay for what you use instead of buying and maintaining your own servers. It's more flexible because you can adjust resources as needed without spending a lot upfront.

Cloud Concept 2:
Vertical scaling means upgrading one machine to make it more powerful, while horizontal scaling means adding more machines to share the workload. I'd use horizontal scaling for a busy website or a large data pipeline, and vertical scaling when training a model that needs more memory or GPU power.

The viral product launch would need horizontal scaling to handle the jump from 1,000 to 100,000 users.

The model training job would need vertical scaling to get a faster GPU and more RAM.

The pipeline processing 10,000 files would need horizontal scaling so the work can be split across multiple machines.

Cloud Concept 3:
Gmail is SaaS because it's ready-to-use software. Azure VMs and AWS S3 are IaaS because they provide cloud infrastructure. GitHub Codespaces and Snowflake are PaaS because they manage the platform for you. Supabase is BaaS because it provides backend services.

IaaS lets you rent infrastructure while managing the software. PaaS lets you build without managing servers. SaaS is software that's already built and ready to use.

Cloud Concept 4:
Databricks and Snowflake handle a lot of the setup and maintenance for you, while AWS and GCP give you more control. Managed platforms are easier to use, but you give up some flexibility and control over the infrastructure.

Cloud Concept 5:
Cloud computing may not be the best option when you have predictable workloads and already own the equipment, since maintaining your own servers could be cheaper in the long run.

Cloud Landscape Question 1:
The three major cloud providers are AWS, Microsoft Azure, and Google Cloud.

AWS offers a wide range of services and works well for businesses of all sizes. Azure is popular with companies already using Microsoft products. Google Cloud is strong in data analytics and AI, making it a good choice for data-focused companies.

Cloud Landscape Question 2:
Code the Dream switched from Azure to Supabase because it's easier to set up, has a free option, and is simpler for beginners to use.

This shows me that when choosing a cloud tool, I should consider cost, ease of use, and whether it fits my project.

Cloud Landscape Question 3:
For storing 10 TB of images, I would use AWS S3 for object storage.

For training an ML model with a GPU, I would use AWS EC2 for cloud computing.

For hosting a web API that scales automatically, I would use AWS Lambda for serverless computing.

For sending data to an LLM and getting a response, I would use the OpenAI API.

Cloud Landscape Question 4:
I would build a healthcare analytics project using Supabase to store data and Python with the OpenAI API to analyze it and generate summaries.

Using one provider could make everything easier to manage, but using multiple providers gives me more flexibility to choose the best tools