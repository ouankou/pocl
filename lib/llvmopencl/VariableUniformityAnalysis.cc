// Implementation for VariableUniformityAnalysis function pass.
//
// Copyright (c) 2013-2019 Pekka Jääskeläinen
//               2024 Pekka Jääskeläinen / Intel Finland Oy
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#include "CompilerWarnings.h"
IGNORE_COMPILER_WARNING("-Wmaybe-uninitialized")
#include <llvm/ADT/Twine.h>
POP_COMPILER_DIAGS
IGNORE_COMPILER_WARNING("-Wunused-parameter")
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/PostDominators.h"
#include "llvm/Analysis/VectorUtils.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/ValueSymbolTable.h"
#include "llvm/Support/CommandLine.h"
POP_COMPILER_DIAGS

#include "Barrier.h"
#include "Kernel.h"
#include "KernelCompilerUtils.h"
#include "LLVMUtils.h"
#include "VariableUniformityAnalysis.h"
#include "VariableUniformityAnalysisResult.hh"
#include "Workgroup.h"
#include "WorkitemHandler.h"

#include <iostream>
#include <map>
#include <sstream>

#include "pocl_llvm_api.h"

// #define DEBUG_UNIFORMITY_ANALYSIS

#ifdef DEBUG_UNIFORMITY_ANALYSIS
#include "DebugHelpers.h"
#endif

#define PASS_NAME "pocl-vua"
#define PASS_CLASS pocl::VariableUniformityAnalysis
#define PASS_DESC                                                              \
  "Analyses the variables of the function for uniformity (same value across "  \
  "WIs)."

namespace pocl {

using namespace llvm;

// Returns true for calls that only calculate a value from their operands.
static bool isUniformIfOperandsAre(const llvm::CallInst &Call) {
  return isTriviallyVectorizable(Call.getIntrinsicID());
}

// Recursively mark the canonical induction variable PHI as uniform.
// If there's a canonical induction variable in loops, the variable
// update for each iteration should be uniform. Note: this does not yet
// imply all the work-items execute the loop same number of times!
void VariableUniformityAnalysisResult::markInductionVariables(Function &F,
                                                              llvm::Loop &L) {

  if (llvm::PHINode *inductionVar = L.getCanonicalInductionVariable()) {
#ifdef DEBUG_UNIFORMITY_ANALYSIS
    std::cerr << "### canonical induction variable, assuming uniform:";
    inductionVar->dump();
#endif
    setUniform(&F, inductionVar);
  }
  for (llvm::Loop *Subloop : L.getSubLoops()) {
    markInductionVariables(F, *Subloop);
  }
}

bool VariableUniformityAnalysisResult::runOnFunction(
    Function &F, llvm::LoopInfo &LI, llvm::PostDominatorTree &PDT) {

  if (!isKernelToProcess(F))
    return false;

#ifdef DEBUG_UNIFORMITY_ANALYSIS
  std::cerr << "### refreshing VUA" << std::endl;
  dumpCFG(F, F.getName().str() + ".vua.dot");
  F.dump();
#endif

  /* Do the actual analysis on-demand except for the basic blocks and the
     PHI nodes, which need the control flow. */
  uniformityCache_[&F].clear();

  for (llvm::LoopInfo::iterator i = LI.begin(), e = LI.end(); i != e; ++i) {
    llvm::Loop *L = *i;
    markInductionVariables(F, *L);
  }

  analyzeDivergence(F, PDT);
  return false;
}

/**
 * Returns true in case the value should be privatized, e.g., a copy
 * should be created for each parallel work-item.
 *
 * This is not the same as !isUniform() because of some of the allocas.
 * Specifically, the loop iteration variables are sometimes uniform, 
 * that is, each work item sees the same induction variable value at every iteration, 
 * but the variables should be still replicated to avoid multiple increments
 * of the same induction variable by each work-item.
 */
bool VariableUniformityAnalysisResult::shouldBePrivatized(llvm::Function *F,
                                                          llvm::Value *Val) {
  if (!isUniform(F, Val)) return true;
  
  /* Check if the value is stored in stack (is an alloca or writes to an alloca). */
  /* It should be enough to context save the initial alloca and the stores to
     make sure each work-item gets their own stack slot and they are updated.
     How the value (based on which of those allocas) is computed does not matter as
     we are deadling with uniform computation. */

  if (isa<AllocaInst>(Val)) return true;

  if (isa<StoreInst>(Val) &&
      isa<AllocaInst>(dyn_cast<StoreInst>(Val)->getPointerOperand())) return true;
  return false;
}

// Returns true if the result can differ between the work-items even if all the
// operands are the same.
static bool isVaryingSource(VariableUniformityAnalysisResult &VUA,
                            llvm::Instruction &I) {
  if (I.isAtomic())
    return true;
  if (auto *Call = dyn_cast<CallInst>(&I))
    return !isUniformIfOperandsAre(*Call) &&
           !VUA.isUniform(I.getFunction(), &I);
  if (isa<AllocaInst>(I)) {
    // Follow only what is written by plain stores to the variable.
    for (const User *U : I.users()) {
      if (auto *Store = dyn_cast<StoreInst>(U)) {
        if (Store->getValueOperand() == &I)
          return true;
      } else if (!isa<LoadInst>(U) &&
                 !cast<Instruction>(U)->isLifetimeStartOrEnd())
        return true;
    }
    return false;
  }
  // The local and global ids are variables.
  for (llvm::Value *Operand : I.operands())
    if (isa<GlobalVariable>(Operand) &&
        !VUA.isUniform(I.getFunction(), Operand))
      return true;
  return false;
}

/**
 * Divergence analysis of the basic blocks and the PHI nodes.
 *
 * Define:
 * Uniform BB. A basic block which is known to be executed by all or none
 * of the work-items, that is, a BB where it's known safe to add a barrier.
 * If it is in a loop, this has to hold for each iteration.
 *
 * Varying BB. A basic block where work-items *might* diverge.
 *
 * Uniform PHI. All work-items that execute it get the same value.
 *
 * Start with the values that can differ between the work-items, and propagate
 * this to everything that depends on them:
 *
 * a) Instructions that use a varying value, and variables it is stored to.
 * b) After a branch with a varying condition the work-items can take different
 *    paths until they meet again in the immediate post-dominator. The blocks
 *    in between are varying. If the branch can leave a loop, these include all
 *    blocks of the loop, as some work-items can already be in the next
 *    iteration, or done. PHIs in the blocks in between, and in the block where
 *    the paths meet, are varying since their value depends on the path.
 * c) Variables that are written in a varying BB.
 *
 * All the blocks and PHIs that are not reached by this are uniform.
 */
void VariableUniformityAnalysisResult::analyzeDivergence(
    llvm::Function &F, llvm::PostDominatorTree &PDT) {

  SmallPtrSet<const Value *, 32> Varying;
  SmallVector<Value *, 32> Worklist;
  auto MarkVarying = [&](Value *V) {
    if (Varying.insert(V).second)
      Worklist.push_back(V);
  };

  for (BasicBlock &BB : F)
    for (Instruction &I : BB)
      if (isVaryingSource(*this, I))
        MarkVarying(&I);

  while (!Worklist.empty()) {
    Value *V = Worklist.pop_back_val();

    if (auto *BB = dyn_cast<BasicBlock>(V)) {
      for (Instruction &I : *BB)
        if (auto *Store = dyn_cast<StoreInst>(&I))
          if (isa<AllocaInst>(Store->getPointerOperand()))
            MarkVarying(Store->getPointerOperand());
      continue;
    }

    auto *I = cast<Instruction>(V);
    for (User *U : I->users())
      MarkVarying(U);
    if (auto *Store = dyn_cast<StoreInst>(I))
      if (isa<AllocaInst>(Store->getPointerOperand()))
        MarkVarying(Store->getPointerOperand());

    if (!I->isTerminator() || I->getNumSuccessors() < 2)
      continue;
    // There is no block where the paths meet if they end in different ones.
    const DomTreeNode *Node = PDT.getNode(I->getParent());
    const DomTreeNode *IPDom = Node ? Node->getIDom() : nullptr;
    const BasicBlock *Meet = IPDom ? IPDom->getBlock() : nullptr;
    SmallPtrSet<BasicBlock *, 16> Visited;
    SmallVector<BasicBlock *, 16> Paths(successors(I->getParent()));
    while (!Paths.empty()) {
      BasicBlock *BB = Paths.pop_back_val();
      if (!Visited.insert(BB).second)
        continue;
      for (PHINode &Phi : BB->phis())
        MarkVarying(&Phi);
      if (BB == Meet)
        continue;
      MarkVarying(BB);
      append_range(Paths, successors(BB));
    }
  }

  for (BasicBlock &BB : F) {
    setUniform(&F, &BB, !Varying.count(&BB));
    for (PHINode &Phi : BB.phis())
      if (!Varying.count(&Phi))
        setUniform(&F, &Phi);
  }
}

const bool *
VariableUniformityAnalysisResult::lookupUniformity(llvm::Function *F,
                                                   llvm::Value *V) const {
  UniformityIndex &Cache = uniformityCache_[F];
  UniformityIndex::iterator I = Cache.find(V);
  if (I == Cache.end())
    return nullptr;
  if (I->second.Handle != V) {
    // the cached value was deleted, and V reuses its address
    Cache.erase(I);
    return nullptr;
  }
  return &I->second.IsUniform;
}

bool VariableUniformityAnalysisResult::isUniformityAnalyzed(
    llvm::Function *F, llvm::Value *V) const {
  return lookupUniformity(F, V) != nullptr;
}

bool VariableUniformityAnalysisResult::continueTogether(llvm::BasicBlock *BB) {
  llvm::Function *F = BB->getParent();
  if (!isUniform(F, BB))
    return false;
#if LLVM_MAJOR >= 23
  if (isa<llvm::UncondBrInst>(BB->getTerminator()))
    return true;
  auto *Br = dyn_cast<llvm::CondBrInst>(BB->getTerminator());
#else
  auto *Br = dyn_cast<llvm::BranchInst>(BB->getTerminator());
  if (Br != nullptr && Br->isUnconditional())
    return true;
#endif
  return Br != nullptr && isUniform(F, Br->getCondition());
}

/**
 * Simple uniformity analysis that recursively analyses all the
 * operands affecting the value.
 *
 * Known uniform Values that act as "leafs" in the recursive uniformity
 * check logic:
 * a) kernel arguments
 * b) constants
 * c) OpenCL C identifiers that are constant for all work-items in a work-group
 * 
 */
bool VariableUniformityAnalysisResult::isUniform(llvm::Function *F,
                                                 llvm::Value *V) {

  if (const bool *Cached = lookupUniformity(F, V))
    return *Cached;

  if (llvm::BasicBlock *BB = dyn_cast<llvm::BasicBlock>(V)) {
    if (BB == &F->getEntryBlock()) {
      setUniform(F, V, true);
      return true;
    }
  }

  if (isa<llvm::Argument>(V)) {
    setUniform(F, V, true);
    return true;
  }

  llvm::Module *M = F->getParent();
  if (isa<llvm::Constant>(V) && !(V == M->getGlobalVariable(LID_G_NAME(0)) ||
                                  V == M->getGlobalVariable(LID_G_NAME(1)) ||
                                  V == M->getGlobalVariable(LID_G_NAME(2)) ||
                                  V == M->getGlobalVariable(GID_G_NAME(0)) ||
                                  V == M->getGlobalVariable(GID_G_NAME(1)) ||
                                  V == M->getGlobalVariable(GID_G_NAME(2)))) {
    setUniform(F, V, true);
    return true;
  }

  if (isa<llvm::AllocaInst>(V)) {
    /* Allocas might or might not be divergent. These are produced 
       from work-item private arrays or the PHIsToAllocas. It depends
       what is written to them whether they are really divergent. 
       
       We need to figure out if any of the stores to the alloca contain 
       work-item id dependent data. Take a white listing approach that
       detects the ex-phi allocas of loop iteration variables of non-diverging
       loops. 

       Currently the following case is white listed:
       a) are scalars, and
       b) are accessed only with load and stores (e.g. address not taken) from
          uniform basic blocks, and
       c) the stored data is uniform

       Because alloca data can be modified in loops and thus be dependent on
       itself, we need a bit involved mechanism to handle it. First create 
       a copy of the uniformity cache, then assume the alloca itself is uniform, 
       then check if all the stores to the alloca contain uniform data. If
       our initial assumption was wrong, restore the cache from the backup.
    */
    UniformityCache backupCache(uniformityCache_);
    setUniform(F, V);

    bool isUniformAlloca = true;
    llvm::Instruction *instruction = dyn_cast<llvm::AllocaInst>(V);
    for (Instruction::use_iterator ui = instruction->use_begin(),
           ue = instruction->use_end();
         ui != ue; ++ui) {
      llvm::Instruction *user = cast<Instruction>(ui->getUser());
      if (user == NULL) continue;
      
      llvm::StoreInst *store = dyn_cast<llvm::StoreInst>(user);
      if (store) {
        if (!isUniform(F, store->getValueOperand()) ||
            !isUniform(F, store->getParent())) {
          if (!isUniform(F, store->getParent())) {
#ifdef DEBUG_UNIFORMITY_ANALYSIS
            std::cerr << "### alloca was written in a non-uniform BB" << std::endl;
            store->getParent()->dump();
            /* TODO: This is a problematic chicken-egg situation because the 
               BB uniformity check ends up analyzing allocas in phi-removed code:
               the loop constructs refer to these allocas and at that point we
               do not yet know if the BB itself is uniform. This leads to not
               being able to detect loop iteration variables as uniform. */
#endif          
          }
          isUniformAlloca = false;
          break;
        }
      } else if (isa<llvm::LoadInst>(user) || isa<llvm::BitCastInst>(user)) {
      } else if (isa<llvm::CallInst>(user)) {
        CallInst *CallInstr = dyn_cast<CallInst>(user);
        Function *Callee = CallInstr->getCalledFunction();
        if (Callee != nullptr &&
            (Callee->getName().starts_with("llvm.lifetime.end") ||
             Callee->getName().starts_with("llvm.lifetime.start"))) {
#ifdef DEBUG_UNIFORMITY_ANALYSIS
          std::cerr << "### alloca is used by llvm.lifetime" << std::endl;
          user->dump();
#endif
        } else {
#ifdef DEBUG_UNIFORMITY_ANALYSIS
          std::cerr << "### alloca has a suspicious user" << std::endl;
          user->dump();
#endif
          isUniformAlloca = false;
          break;
        }
      } else {
#ifdef DEBUG_UNIFORMITY_ANALYSIS
        std::cerr << "### alloca has a suspicious user" << std::endl;
        user->dump();
#endif
        isUniformAlloca = false;
        break;
      }
    }

    if (!isUniformAlloca) {
      // restore the old uniform data as our guess was wrong
      uniformityCache_ = backupCache;
    }
    setUniform(F, V, isUniformAlloca);
    
    return isUniformAlloca;
  }

  /* TODO: global memory loads are uniform in case they are accessing
     the higher scope ids (group_id_?). */
  if (isa<llvm::LoadInst>(V)) {
    llvm::LoadInst *load = dyn_cast<llvm::LoadInst>(V);
    llvm::Value *pointer = load->getPointerOperand();
    llvm::Module *M = load->getParent()->getParent()->getParent();

    if (pointer == M->getGlobalVariable("_group_id_x") ||
        pointer == M->getGlobalVariable("_group_id_y") ||
        pointer == M->getGlobalVariable("_group_id_z") ||
        pointer == M->getGlobalVariable("_work_dim") ||
        pointer == M->getGlobalVariable("_num_groups_x") ||
        pointer == M->getGlobalVariable("_num_groups_y") ||
        pointer == M->getGlobalVariable("_num_groups_z") ||
        pointer == M->getGlobalVariable("_global_offset_x") ||
        pointer == M->getGlobalVariable("_global_offset_y") ||
        pointer == M->getGlobalVariable("_global_offset_z") ||
        pointer == M->getGlobalVariable("_local_size_x") ||
        pointer == M->getGlobalVariable("_local_size_y") ||
        pointer == M->getGlobalVariable("_local_size_z") ||
        // Since we support only uniform SG sizes for now:
        pointer == M->getGlobalVariable("_pocl_sub_group_size") ||
        pointer == M->getGlobalVariable(PoclGVarBufferName)) {

      setUniform(F, V, true);
      return true;
    }
  } else if (llvm::CallInst *Call = dyn_cast<llvm::CallInst>(V);
             Call != nullptr && !isUniformIfOperandsAre(*Call)) {
    auto Callee = Call->getCalledFunction();
    if (Callee == nullptr) {
      // Likely inline asm. Cannot analyze uniformity.
      setUniform(F, V, false);
      return false;
    }
    auto CalleeName = Callee->getName();
    bool IsUniformBuiltin = CalleeName == GROUP_ID_BUILTIN_NAME ||
                            CalleeName == GS_BUILTIN_NAME ||
                            CalleeName == LS_BUILTIN_NAME;
    setUniform(F, V, IsUniformBuiltin);
    return IsUniformBuiltin;
  }

  if (isa<llvm::PHINode>(V)) {
    /* The uniform ones have been set by analyzeDivergence() and
       markInductionVariables(). */
    setUniform(F, V, false);
    return false;
  }

  llvm::Instruction *instr = dyn_cast<llvm::Instruction>(V);
  if (instr == NULL) {
    setUniform(F, V, false);
    return false;
  }

  // Atomic operations might look like uniform if only considering the operands
  // (access a global memory location of which ordering by default is not
  // constrained), but their semantics have ordering: Each work-item should get
  // their own value from that memory location.
  if (instr->isAtomic()) {
      setUniform(F, V, false);
      return false;
  }

  // not computed previously, scan all operands of the instruction
  // and figure out their uniformity recursively
  for (unsigned opr = 0; opr < instr->getNumOperands(); ++opr) {    
    llvm::Value *operand = instr->getOperand(opr);
    if (!isUniform(F, operand)) {
      setUniform(F, V, false);
      return false;
    }
  }
  setUniform(F, V, true);
  return true;
}

void VariableUniformityAnalysisResult::setUniform(llvm::Function *F,
                                                  llvm::Value *V,
                                                  bool isUniform) {

  UniformityIndex &Cache = uniformityCache_[F];
  Cache[V] = UniformityEntry{llvm::WeakVH(V), isUniform};

#ifdef DEBUG_UNIFORMITY_ANALYSIS
  std::cerr << "### ";
  if (isUniform) 
    std::cerr << "uniform ";
  else
    std::cerr << "varying ";

  if (isa<llvm::BasicBlock>(V)) {
    std::cerr << "BB: " << V->getName().str() << std::endl;
  } else {
    V->dump();
  }
#endif
}

bool VariableUniformityAnalysisResult::doFinalization(llvm::Module & /*M*/) {
  uniformityCache_.clear();
  return true;
}


llvm::AnalysisKey VariableUniformityAnalysis::Key;

VariableUniformityAnalysis::Result
VariableUniformityAnalysis::run(llvm::Function &F,
                                llvm::FunctionAnalysisManager &AM) {
  llvm::LoopInfo &LI = AM.getResult<llvm::LoopAnalysis>(F);
  llvm::PostDominatorTree &PDT =
      AM.getResult<llvm::PostDominatorTreeAnalysis>(F);

  VariableUniformityAnalysisResult Res;
  Res.runOnFunction(F, LI, PDT);
  return Res;
}

bool VariableUniformityAnalysisResult::invalidate(
    llvm::Function &F, const llvm::PreservedAnalyses PA,
    llvm::AnalysisManager<llvm::Function>::Invalidator &Inv) {
  // TODO: this is required by the LoopPasses that use this analysis; however,
  // it's most likely incorrect. We should convert LoopPasses to FunctionPasses
  // and properly invalidate VUA
  return false;
#if 0
  auto PAC = PA.getChecker<VariableUniformityAnalysis>();
  bool Preserved = (PAC.preserved() ||
    PAC.preservedSet<AllAnalysesOn<Function>>());
  if (!Preserved) {
    uniformityCache_.erase(&F);
  }
  return !Preserved;
#endif
}

REGISTER_NEW_FANALYSIS(PASS_NAME, PASS_CLASS, PASS_DESC);

} // namespace pocl
