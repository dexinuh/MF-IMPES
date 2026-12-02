# Adapted from the user's validated CUDA 12.4 Jutul SLURM setup.
using TOML
project_path=Base.active_project()
project_dir=dirname(project_path)
mkpath(project_dir)
project=isfile(project_path) ? TOML.parsefile(project_path) : Dict{String,Any}()
extras=get!(project,"extras",Dict{String,Any}())
extras["CUDA_Runtime_jll"]="76a88914-d11a-5bdc-97e0-2f5a05c973a2"
extras["CUDA_Compiler_jll"]="d1e2174e-dfdc-576e-b43e-73b79eb1aca8"
prefs_path=joinpath(project_dir,"LocalPreferences.toml")
prefs=isfile(prefs_path) ? TOML.parsefile(prefs_path) : Dict{String,Any}()
for name in ("CUDA_Runtime_jll","CUDA_Compiler_jll")
  block=get!(prefs,name,Dict{String,Any}())
  block["version"]="12.4"
  block["local"]=false
end
for (path,record) in ((project_path,project),(prefs_path,prefs))
  content=sprint(io->TOML.print(io,record))
  if !isfile(path) || read(path,String)!=content
    write(path,content)
  end
end
println("CUDA.jl 12.4 LocalPreferences configured: ",prefs_path)
